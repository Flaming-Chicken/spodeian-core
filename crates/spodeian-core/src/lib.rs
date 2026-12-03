//! # Spodeian Core
//!
//! **Stability: Stable** — semver-guaranteed since v1.0
//!
//! The central ecosystem umbrella facade re-exporting all Spodeian micro-crates:
//! - `parallel`: Zero-overhead Rayon and WASM concurrency facade (`spodeian-parallel`).
//! - `telemetry`: Zero-cost tracing subscriber, panic hooks, and in-memory log buffer (`spodeian-telemetry`).
//! - `tokens`: WCAG AAA design tokens, KaTeX math symbols, and color presets (`spodeian-tokens`).
//! - `export`: Universal serialization (JSON, CSV, Bincode, SafeTensors, BSON) (`spodeian-export`).
//! - `cache`: Preferential multi-tier caching (Web Cache API, IndexedDB, CAS) (`spodeian-cache`).
//! - `persist`: Versioned cross-platform JSON/RON app-state persistence and browser storage health (`spodeian-persist`).
//! - `web_utils`: WebAssembly DOM helpers, clipboard, and blob transfers (`spodeian-web-utils`).
//! - `leptos_ui`: Web/Leptos UI helpers, DOM accessibility bridges, focus trapping, and view models (`spodeian-leptos-ui`).
//! - `ui`: Reusable `egui` components, responsive layout constraints, and diagnostic viewers (`spodeian-ui`).
//! - `lake`: Local Apache Parquet data lake, Arrow streaming, and metadata registry (`sml-lake`).
//! - `ml_utils`: Candle neural inference, SafeTensors loader, RLS online adaptation, and dynamic heads (`sml-runtime`).
//! - `kernel`: Hardware WebGPU (WGSL) compute shaders and CPU fallback contexts (`sml-kernel`).
//! - `schema`: Typed schema validation and serialization contracts (`sml-schema`).
//!
//! # Example
//!
//! ```rust
//! use spodeian_core::prelude::*;
//!
//! // Online sliding statistics with O(1) constant-time updates
//! let mut stats = OnlineSlidingStats::new(5);
//! stats.push(10.0);
//! stats.push(12.0);
//! stats.push(11.0);
//! assert_eq!(stats.len(), 3);
//! assert!((stats.mean() - 11.0).abs() < 1e-6);
//! ```

#[cfg(feature = "parallel")]
pub use spodeian_parallel as parallel;

#[cfg(feature = "telemetry")]
pub use spodeian_telemetry as telemetry;

#[cfg(feature = "tokens")]
pub use spodeian_tokens as tokens;

#[cfg(feature = "export")]
pub use spodeian_export as export;

#[cfg(feature = "cache")]
pub use spodeian_cache as cache;

#[cfg(feature = "persist")]
pub use spodeian_persist as persist;

#[cfg(feature = "web-utils")]
pub use spodeian_web_utils as web_utils;

#[cfg(feature = "leptos-ui")]
pub use spodeian_leptos_ui as leptos_ui;

#[cfg(feature = "ui")]
pub use spodeian_ui as ui;

#[cfg(feature = "provenance")]
pub use spodeian_provenance as provenance;

#[cfg(feature = "stats")]
pub use spodeian_stats as stats;

#[cfg(feature = "forecast")]
pub use spodeian_forecast as forecast;

#[cfg(feature = "audio")]
pub use spodeian_audio as audio;

#[cfg(feature = "lake")]
pub use sml_lake as lake;

#[cfg(feature = "ml-utils")]
pub use sml_runtime as ml_utils;

#[cfg(feature = "infer")]
pub use sml_infer as infer;

#[cfg(feature = "kernel")]
pub use sml_kernel as kernel;

#[cfg(feature = "schema")]
pub use sml_schema as schema;

/// Standard prelude re-exporting common ecosystem traits and types.
pub mod prelude {
    #[cfg(feature = "parallel")]
    pub use spodeian_parallel::prelude::*;

    #[cfg(feature = "web-utils")]
    pub use spodeian_web_utils::{
        RuntimeTarget, hardware_concurrency, has_webgpu_support, is_tauri_desktop, is_wasm_browser,
    };

    #[cfg(feature = "telemetry")]
    pub use spodeian_telemetry::{
        LogEntry, LogRingBuffer, global_ring_buffer, init_default, init_telemetry,
    };

    #[cfg(feature = "tokens")]
    pub use spodeian_tokens::*;

    #[cfg(feature = "ui")]
    pub use spodeian_ui::ScreenConstraints;

    #[cfg(feature = "lake")]
    pub use sml_lake::{
        SyntheticAcousticGenerator, SyntheticMarketGenerator, TabularDataset, TabularSchema,
    };

    #[cfg(feature = "kernel")]
    pub use sml_kernel::{KernelBackendSummary, KernelDevice, WgpuContext};

    #[cfg(feature = "ml-utils")]
    pub use sml_runtime::{
        ComputeDevice, ComputeRouter, ContinuousIntegrator, EulerStepper, ExponentialMovingAverage,
        GoldenParityHarness, HeunPredictorCorrector, LbfgsCurvatureTracker, LbfgsOptimizer,
        OnlineSlidingCovariance, OnlineSlidingStats, ParityReport, Rk4Stepper, RollingWindow,
        StepResult,
    };
}
