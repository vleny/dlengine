//! Direct ONNX Runtime session layer for the inference engine.
//!
//! The engine performs its own preprocessing and decoding per the Vleny profiles, so it only
//! needs session creation, one warmup forward pass and raw tensor output extraction. Session
//! options follow `ultralytics-inference` 0.0.71 (`src/model.rs`: `load_session`, `warmup`,
//! `run_input`, `ort_environment`).

use crate::err::{CErr, CResult, Code};
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::TensorRef;
use std::path::Path;

fn environment() -> Result<ort::environment::Environment, String> {
    static ENV: std::sync::Mutex<Option<ort::environment::Environment>> = std::sync::Mutex::new(None);
    let mut env = ENV.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if env.is_none() {
        *env = Some(
            ort::init()
                .build()
                .map_err(|e| format!("Failed to create the ONNX Runtime environment: {e}"))?,
        );
    }
    Ok(env.clone().expect("environment was just built"))
}

pub struct Backend {
    session: Session,
    input_name: String,
    output_names: Vec<String>,
}

impl Backend {
    /// Load an ONNX model and run one warmup pass at `[batch, 3, height, width]`.
    /// Errors carry `(terminal, message)`: deterministic backend failures are terminal,
    /// resource/IO failures are transient.
    pub fn load(path: &Path, height: usize, width: usize, batch: usize) -> Result<Self, (bool, String)> {
        let env = environment().map_err(|msg| (true, msg))?;
        let num_threads = std::thread::available_parallelism().map_or(4, std::num::NonZero::get);
        let mut builder = Session::builder(&env)
            .map_err(|e| (true, format!("Failed to create session builder: {e}")))?;
        builder = builder
            .with_optimization_level(GraphOptimizationLevel::All)
            .map_err(|e| (true, format!("Failed to set optimization level: {e}")))?
            .with_intra_threads(num_threads)
            .map_err(|e| (true, format!("Failed to set intra-op thread count: {e}")))?
            .with_inter_threads(1)
            .map_err(|e| (true, format!("Failed to set inter-op thread count: {e}")))?
            .with_memory_pattern(true)
            .map_err(|e| (true, format!("Failed to enable memory pattern: {e}")))?;
        let session = builder
            .commit_from_file(path)
            .map_err(|e| (true, format!("Failed to load model: {e}")))?;
        let input_name = session
            .inputs()
            .first()
            .map(|i| i.name().to_string())
            .ok_or_else(|| (true, "model has no input tensor".to_string()))?;
        let output_names: Vec<String> = session.outputs().iter().map(|o| o.name().to_string()).collect();
        let mut backend = Self { session, input_name, output_names };
        let dummy = vec![0f32; batch * 3 * height * width];
        backend
            .run(&dummy, &[batch, 3, height, width])
            .map_err(|e| (true, e.message))?;
        Ok(backend)
    }

    /// Run a raw forward pass with a flat NCHW `f32` tensor and return every graph output as
    /// `(name, shape, flat_data)` in graph output order.
    pub fn run(&mut self, input: &[f32], shape: &[usize]) -> CResult<Vec<(String, Vec<usize>, Vec<f32>)>> {
        let shape_i64: Vec<i64> = shape.iter().map(|&d| d as i64).collect();
        let tensor = TensorRef::from_array_view((shape_i64, input))
            .map_err(|e| CErr::new(Code::EngineUnavailable, format!("Failed to create input tensor: {e}")))?;
        let outputs = self
            .session
            .run(ort::inputs![self.input_name.as_str() => tensor])
            .map_err(|e| CErr::new(Code::EngineUnavailable, format!("Inference failed: {e}")))?;
        let mut out = Vec::with_capacity(self.output_names.len());
        for name in &self.output_names {
            let value = outputs
                .get(name.as_str())
                .ok_or_else(|| CErr::new(Code::EngineUnavailable, format!("Output '{name}' not found")))?;
            let (shape, data) = value
                .try_extract_tensor::<f32>()
                .map_err(|e| CErr::new(Code::EngineUnavailable, format!("Failed to extract output: {e}")))?;
            let shape_usize: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
            out.push((name.clone(), shape_usize, data.to_vec()));
        }
        Ok(out)
    }
}
