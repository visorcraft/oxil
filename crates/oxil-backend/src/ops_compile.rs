//! MLX graph compilation wrapper with Rust tracing callbacks.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;

use cxx::UniquePtr;

use crate::error::BackendError;
use crate::ffi::raw;
use crate::tensor::Tensor;

type TraceClosure = Rc<dyn Fn(Vec<Tensor>) -> Result<Vec<Tensor>, BackendError>>;

thread_local! {
    static TRACE_CLOSURES: RefCell<HashMap<usize, TraceClosure>> =
        RefCell::new(HashMap::new());
    static TRACE_ERROR: RefCell<Option<BackendError>> = const { RefCell::new(None) };
    static NEXT_TRACE_ID: Cell<usize> = const { Cell::new(1) };
}

fn trace_trampoline(ctx: usize, inputs: &raw::MlxArrayList) -> UniquePtr<raw::MlxArrayList> {
    let mut in_tensors = Vec::with_capacity(raw::mlx_list_len(inputs));
    for i in 0..raw::mlx_list_len(inputs) {
        match raw::mlx_list_clone(inputs, i) {
            Ok(arr) => in_tensors.push(Tensor::from_raw(arr)),
            Err(err) => {
                TRACE_ERROR.with(|slot| *slot.borrow_mut() = Some(err.into()));
                break;
            }
        }
    }
    let closure = TRACE_CLOSURES.with(|slot| slot.borrow().get(&ctx).cloned());
    let result = match closure {
        Some(f) => f(in_tensors),
        None => Err(BackendError::InvalidShape("missing trace closure".into())),
    };
    let mut out_list = raw::mlx_list_new();
    match result {
        Ok(outputs) => {
            for tensor in &outputs {
                raw::mlx_list_push(out_list.pin_mut(), &tensor.inner);
            }
        }
        Err(err) => {
            TRACE_ERROR.with(|slot| *slot.borrow_mut() = Some(err));
            if let Ok(dummy) = raw::array_zeros_f32(&[1]) {
                let dummy = Tensor::from_raw(dummy);
                raw::mlx_list_push(out_list.pin_mut(), &dummy.inner);
            }
        }
    }
    out_list
}

/// A compiled MLX function replayed with fixed input shapes.
///
/// The tracing closure is registered on the thread that calls [`compile_fn`] and
/// removed when this value is dropped on that thread; keep a compiled model on
/// the worker thread that created it (matching the dedicated server worker).
pub struct CompiledFn {
    inner: UniquePtr<raw::MlxCompiled>,
    id: usize,
}

impl CompiledFn {
    /// Invokes the compiled function with `inputs`.
    pub fn call(&self, inputs: &[&Tensor]) -> Result<Vec<Tensor>, BackendError> {
        TRACE_ERROR.with(|slot| *slot.borrow_mut() = None);
        let mut list = raw::mlx_list_new();
        for tensor in inputs {
            raw::mlx_list_push(list.pin_mut(), &tensor.inner);
        }
        let mut out = raw::mlx_compiled_call(&self.inner, &list)?;
        if let Some(err) = TRACE_ERROR.with(|slot| slot.borrow_mut().take()) {
            return Err(err);
        }
        let n = raw::mlx_list_len(&out);
        let mut outputs = Vec::with_capacity(n);
        for i in 0..n {
            outputs.push(Tensor::from_raw(raw::mlx_list_take(out.pin_mut(), i)?));
        }
        Ok(outputs)
    }
}

impl Drop for CompiledFn {
    fn drop(&mut self) {
        let id = self.id;
        TRACE_CLOSURES.with(|slot| {
            slot.borrow_mut().remove(&id);
        });
    }
}

/// Traces and compiles `f` once; captured tensors become graph constants.
pub fn compile_fn<F>(f: F) -> Result<CompiledFn, BackendError>
where
    F: Fn(Vec<Tensor>) -> Result<Vec<Tensor>, BackendError> + 'static,
{
    let id = NEXT_TRACE_ID.with(|next| {
        let id = next.get();
        next.set(id + 1);
        id
    });
    TRACE_CLOSURES.with(|slot| {
        slot.borrow_mut().insert(id, Rc::new(f));
    });
    TRACE_ERROR.with(|slot| *slot.borrow_mut() = None);
    match raw::mlx_compile(trace_trampoline, id) {
        Ok(inner) => Ok(CompiledFn { inner, id }),
        Err(err) => {
            TRACE_CLOSURES.with(|slot| {
                slot.borrow_mut().remove(&id);
            });
            Err(err.into())
        }
    }
}

/// C++-orchestrated decode runner over compiled pre/post traces.
pub struct DecodeRunner {
    inner: UniquePtr<raw::InklingDecodeRunner>,
}

impl DecodeRunner {
    /// Creates an empty runner for the given hidden size and loop bounds.
    pub fn new(
        hidden: usize,
        core_start: usize,
        core_end: usize,
        eps: f32,
    ) -> Result<Self, BackendError> {
        let hidden_i = i32::try_from(hidden)
            .map_err(|_| BackendError::InvalidShape("hidden overflow".into()))?;
        let start_i = i32::try_from(core_start)
            .map_err(|_| BackendError::InvalidShape("core_start overflow".into()))?;
        let end_i = i32::try_from(core_end)
            .map_err(|_| BackendError::InvalidShape("core_end overflow".into()))?;
        Ok(Self {
            inner: raw::inkling_runner_new(hidden_i, start_i, end_i, eps),
        })
    }

    /// Registers decode-time attention config (clip thresholds, log-tau floor, direct slice flag).
    pub fn set_config(
        &mut self,
        qk_clip: f32,
        r_clip: f32,
        log_floor: Option<usize>,
        log_alpha: f32,
        direct_attn: bool,
    ) -> Result<(), BackendError> {
        let floor = i32::try_from(log_floor.unwrap_or(0))
            .map_err(|_| BackendError::InvalidShape("log floor overflow".into()))?;
        raw::inkling_runner_set_config(
            self.inner.pin_mut(),
            qk_clip,
            r_clip,
            floor,
            log_alpha,
            direct_attn,
        );
        Ok(())
    }

    /// Registers per-layer geometry and attention-residual tensors.
    #[allow(clippy::too_many_arguments)]
    pub fn set_layer(
        &mut self,
        layer_idx: usize,
        is_sliding: bool,
        is_boundary: bool,
        n_heads: usize,
        n_kv: usize,
        head_dim: usize,
        d_rel: usize,
        window: usize,
        rel_extent: usize,
        q_scale: &Tensor,
        r_scale: &Tensor,
        rel_proj: &Tensor,
        loop_query: Option<&Tensor>,
    ) -> Result<(), BackendError> {
        let idx = i32::try_from(layer_idx)
            .map_err(|_| BackendError::InvalidShape("layer overflow".into()))?;
        let nh = i32::try_from(n_heads)
            .map_err(|_| BackendError::InvalidShape("heads overflow".into()))?;
        let kv_heads_i =
            i32::try_from(n_kv).map_err(|_| BackendError::InvalidShape("kv overflow".into()))?;
        let hd = i32::try_from(head_dim)
            .map_err(|_| BackendError::InvalidShape("head_dim overflow".into()))?;
        let dr = i32::try_from(d_rel)
            .map_err(|_| BackendError::InvalidShape("d_rel overflow".into()))?;
        let win = i32::try_from(window)
            .map_err(|_| BackendError::InvalidShape("window overflow".into()))?;
        let re = i32::try_from(rel_extent)
            .map_err(|_| BackendError::InvalidShape("rel_extent overflow".into()))?;
        let lq = loop_query.unwrap_or(rel_proj);
        raw::inkling_runner_set_layer(
            self.inner.pin_mut(),
            idx,
            is_sliding,
            is_boundary,
            nh,
            kv_heads_i,
            hd,
            dr,
            win,
            re,
            &q_scale.inner,
            &r_scale.inner,
            &rel_proj.inner,
            loop_query.is_some(),
            &lq.inner,
        );
        Ok(())
    }

    /// Registers one scheduled visit's compiled pre/post traces.
    pub fn add_visit(
        &mut self,
        layer_idx: usize,
        has_messages: bool,
        pre: &CompiledFn,
        post: &CompiledFn,
    ) -> Result<(), BackendError> {
        let idx = i32::try_from(layer_idx)
            .map_err(|_| BackendError::InvalidShape("layer overflow".into()))?;
        let pre_ref = pre
            .inner
            .as_ref()
            .ok_or_else(|| BackendError::InvalidShape("missing compiled pre".into()))?;
        let post_ref = post
            .inner
            .as_ref()
            .ok_or_else(|| BackendError::InvalidShape("missing compiled post".into()))?;
        raw::inkling_runner_add_visit(self.inner.pin_mut(), idx, has_messages, pre_ref, post_ref);
        Ok(())
    }

    /// Registers final attention-residual query and norm tensors.
    pub fn set_final(&mut self, query: &Tensor, norm: &Tensor) {
        raw::inkling_runner_set_final(self.inner.pin_mut(), &query.inner, &norm.inner);
    }

    /// Runs one decode token at absolute `pos` and returns `[hidden, cache..., messages...]`.
    pub fn call(
        &mut self,
        inputs: &[&Tensor],
        pos: usize,
        ring_starts: &[u32],
    ) -> Result<Vec<Tensor>, BackendError> {
        let pos_i = i32::try_from(pos)
            .map_err(|_| BackendError::InvalidShape("position overflow".into()))?;
        // Determine cache ownership before constructing the input list.  The list and
        // the Rust Tensor handles would otherwise make every array appear shared to
        // MLX's `is_donatable()` check inside the C++ runner.
        if inputs.is_empty() || !(inputs.len() - 1).is_multiple_of(6) {
            return Err(BackendError::InvalidShape(
                "decode runner input count is not 1 + 6*n".into(),
            ));
        }
        let visit_count = (inputs.len() - 1) / 6;
        let mut reusable_cache = Vec::with_capacity(visit_count);
        for visit in 0..visit_count {
            let key = inputs[1 + visit * 6 + 4];
            let value = inputs[1 + visit * 6 + 5];
            reusable_cache.push(u8::from(
                raw::mlx_array_is_donatable(&key.inner)
                    && raw::mlx_array_is_donatable(&value.inner),
            ));
        }
        let mut list = raw::mlx_list_new();
        for tensor in inputs {
            raw::mlx_list_push(list.pin_mut(), &tensor.inner);
        }
        let mut out = raw::inkling_runner_call(
            self.inner.pin_mut(),
            &list,
            pos_i,
            &reusable_cache,
            ring_starts,
        )?;
        let n = raw::mlx_list_len(&out);
        let mut outputs = Vec::with_capacity(n);
        for i in 0..n {
            outputs.push(Tensor::from_raw(raw::mlx_list_take(out.pin_mut(), i)?));
        }
        Ok(outputs)
    }
}
