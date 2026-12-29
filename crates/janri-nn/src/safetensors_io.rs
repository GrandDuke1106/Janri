//! Native `.safetensors` serialization & deserialization (`FP32` and `BF16` storage formats)
//! with embedded `OBS_SPEC_VERSION` and `ModelConfig` metadata validation.

use crate::config::{ModelConfig, ModelGeneration};
use crate::params::JanriWeights;
use anyhow::{Context, Result, bail};
use half::bf16;
use janri_obs::{LEGACY_OBS_SPEC_V1_V2, OBS_SPEC_VERSION};
use safetensors::tensor::{Dtype, SafeTensors, TensorView};
use std::collections::HashMap;
use std::path::Path;

/// Storage precision when writing `.safetensors` files.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum SafetensorsDtype {
    #[default]
    F32,
    BF16,
}

/// Returns `true` iff `name` (`shape`) must remain lossless `F32` inside [`SafetensorsDtype::BF16`].
///
/// - Preserves all 1D norm weights, biases, and LayerScale vectors (`shape.len() <= 1`);
/// - For `Janri v2` (`ftt.*`), [`SafetensorsDtype::BF16`] is the inference / distributed Worker
///   wire format: it preserves all **Actor / public-head** non-backbone `pf(...)` matrices executed
///   in exact `FP32` (`ftt.embed.*`, `ftt.cond.*`, `ftt.readout.*`, `*cond_gb.weight`, `ftt.*.rel_bias`)
///   so distributed `wire_bf16 = true` Workers match Master `FP32` readouts bit-for-bit without
///   sub-ULP `AdamW` staircase quantization or Macro-Step 1 `log_rho != 0` drift, while compressing
///   training-only `ftt.q_oracle.*` (never loaded by inference Workers, and always saved in
///   [`SafetensorsDtype::F32`] for unstripped training/warm-start checkpoints) and leaving
///   `Janri v1` tensors untouched.
#[inline]
pub fn keep_tensor_fp32_in_bf16_safetensors(name: &str, shape: &[usize]) -> bool {
    if shape.len() <= 1 {
        return true;
    }
    if !name.starts_with("ftt.") || name.starts_with("ftt.q_oracle.") {
        return false;
    }
    name.starts_with("ftt.embed.")
        || name.starts_with("ftt.cond.")
        || name.starts_with("ftt.critic_cond.")
        || name.starts_with("ftt.readout.")
        || name.ends_with("cond_gb.weight")
        || name.ends_with(".rel_bias")
}

impl JanriWeights {
    /// Serialize weights directly into an in-memory `.safetensors` byte buffer (`FP32` or `BF16`,
    /// optionally stripping `ftt.q_oracle.*` for inference/deployment).
    pub fn to_safetensors_bytes(
        &self,
        dtype: SafetensorsDtype,
        strip_oracle_for_inference: bool,
    ) -> Result<Vec<u8>> {
        let target = if strip_oracle_for_inference && self.config.has_oracle_critic {
            std::borrow::Cow::Owned(self.strip_oracle_critic())
        } else {
            std::borrow::Cow::Borrowed(self)
        };

        let mut raw_buffers: Vec<(String, Vec<usize>, Dtype, Vec<u8>)> =
            Vec::with_capacity(target.tensors.len());

        for pt in &target.tensors {
            match dtype {
                SafetensorsDtype::F32 => {
                    let mut bytes = Vec::with_capacity(pt.data.len() * 4);
                    for &v in &pt.data {
                        bytes.extend_from_slice(&v.to_le_bytes());
                    }
                    raw_buffers.push((pt.name.clone(), pt.shape.clone(), Dtype::F32, bytes));
                }
                SafetensorsDtype::BF16 => {
                    // Keep 1D vectors and V2 `pf(...)` exact-FP32 embedding/conditioning/readout
                    // matrices in lossless `F32` (~4% size) while compressing 96% Transformer
                    // backbone `pc(...)` matrices to `BF16`.
                    if keep_tensor_fp32_in_bf16_safetensors(&pt.name, &pt.shape) {
                        let mut bytes = Vec::with_capacity(pt.data.len() * 4);
                        for &v in &pt.data {
                            bytes.extend_from_slice(&v.to_le_bytes());
                        }
                        raw_buffers.push((pt.name.clone(), pt.shape.clone(), Dtype::F32, bytes));
                    } else {
                        let mut bytes = Vec::with_capacity(pt.data.len() * 2);
                        for &v in &pt.data {
                            let b = bf16::from_f32(v).to_bits();
                            bytes.extend_from_slice(&b.to_le_bytes());
                        }
                        raw_buffers.push((pt.name.clone(), pt.shape.clone(), Dtype::BF16, bytes));
                    }
                }
            }
        }

        let views: Vec<(&str, TensorView<'_>)> = raw_buffers
            .iter()
            .map(|(name, shape, dt, bytes)| {
                let tv =
                    TensorView::new(*dt, shape.clone(), bytes).expect("valid safetensors view");
                (name.as_str(), tv)
            })
            .collect();

        let mut metadata = HashMap::new();
        metadata.insert("format".to_string(), "janri".to_string());
        metadata.insert("obs_spec".to_string(), OBS_SPEC_VERSION.to_string());
        metadata.insert(
            "generation".to_string(),
            target.config.generation.as_str().to_string(),
        );
        metadata.insert(
            "model_config".to_string(),
            serde_json::to_string(&target.config)?,
        );

        safetensors::tensor::serialize(views, &Some(metadata))
            .context("failed to serialize safetensors")
    }

    /// Save weights to a `.safetensors` file (optionally stripping `ftt.q_oracle.*` for deployment).
    pub fn save_safetensors(
        &self,
        path: &Path,
        dtype: SafetensorsDtype,
        strip_oracle_for_inference: bool,
    ) -> Result<()> {
        let serialized = self.to_safetensors_bytes(dtype, strip_oracle_for_inference)?;
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, serialized)
            .with_context(|| format!("failed to write {}", path.display()))?;
        Ok(())
    }

    /// Load `JanriWeights` (`Janri v1` or `Janri v2`, auto-upgrading `v2_arch_version == 2` to `3`).
    pub fn load_safetensors(path: &Path) -> Result<Self> {
        let bytes =
            std::fs::read(path).with_context(|| format!("failed to read {}", path.display()))?;
        Self::load_safetensors_from_bytes(&bytes)
    }

    /// Load raw `.safetensors` weights without invoking `upgrade_v2_arch_v2_to_v3()` (used by invariant tests).
    pub fn load_safetensors_raw_no_upgrade(path: &Path) -> Result<Self> {
        let bytes =
            std::fs::read(path).with_context(|| format!("failed to read {}", path.display()))?;
        Self::load_safetensors_from_bytes_inner(&bytes, false)
    }

    pub fn load_safetensors_from_bytes(bytes: &[u8]) -> Result<Self> {
        Self::load_safetensors_from_bytes_inner(bytes, true)
    }

    fn load_safetensors_from_bytes_inner(bytes: &[u8], auto_upgrade_v2: bool) -> Result<Self> {
        let (_, header_meta) = SafeTensors::read_metadata(bytes)
            .context("failed to parse safetensors metadata header")?;
        let meta_map = header_meta
            .metadata()
            .as_ref()
            .context("missing __metadata__ in Janri .safetensors file")?;

        let cfg_str = meta_map
            .get("model_config")
            .context("missing 'model_config' in .safetensors metadata")?;
        let config: ModelConfig =
            serde_json::from_str(cfg_str).context("invalid 'model_config' JSON in .safetensors")?;

        if let Some(spec) = meta_map.get("obs_spec") {
            let valid = match config.generation {
                ModelGeneration::V1 => spec == OBS_SPEC_VERSION || spec == LEGACY_OBS_SPEC_V1_V2,
                ModelGeneration::V2 => {
                    if config.v2_arch_version == 2 {
                        spec == LEGACY_OBS_SPEC_V1_V2 || spec == OBS_SPEC_VERSION
                    } else {
                        spec == OBS_SPEC_VERSION
                    }
                }
            };
            if !valid {
                bail!(
                    "observation spec mismatch: checkpoint has '{spec}' (gen={:?}, arch={}), runtime expects '{OBS_SPEC_VERSION}'",
                    config.generation,
                    config.v2_arch_version
                );
            }
        }

        if config.generation == ModelGeneration::V2
            && (!config.is_ftt_v2 || (config.v2_arch_version != 2 && config.v2_arch_version != 3))
        {
            bail!(
                "legacy Janri v2 checkpoint rejected (is_ftt_v2={}, v2_arch_version={}; expected 2 or 3); load `janri_v1_ppo.safetensors` (`v1`) or a refactored `Janri v2` (`v2_arch_version == 2` or `3`) checkpoint",
                config.is_ftt_v2,
                config.v2_arch_version
            );
        }

        let st = SafeTensors::deserialize(bytes).context("invalid safetensors payload")?;

        // Build canonical skeleton matching the checkpoint's on-disk arch version.
        let mut skeleton =
            if config.generation == ModelGeneration::V2 && config.v2_arch_version == 2 {
                Self::init_v2_arch2_skeleton(config)
            } else {
                Self::init(config, 0)
            };
        for pt in &mut skeleton.tensors {
            let view = st
                .tensor(&pt.name)
                .with_context(|| format!("missing tensor '{}' in .safetensors", pt.name))?;
            if view.shape() != pt.shape.as_slice() {
                bail!(
                    "shape mismatch for '{}': got {:?}, expected {:?}",
                    pt.name,
                    view.shape(),
                    pt.shape
                );
            }
            let raw = view.data();
            match view.dtype() {
                Dtype::F32 => {
                    for (dst, &chunk) in pt.data.iter_mut().zip(raw.as_chunks::<4>().0) {
                        *dst = f32::from_le_bytes(chunk);
                    }
                }
                Dtype::BF16 => {
                    for (dst, &chunk) in pt.data.iter_mut().zip(raw.as_chunks::<2>().0) {
                        let bits = u16::from_le_bytes(chunk);
                        *dst = bf16::from_bits(bits).to_f32();
                    }
                }
                Dtype::F16 => {
                    for (dst, &chunk) in pt.data.iter_mut().zip(raw.as_chunks::<2>().0) {
                        let bits = u16::from_le_bytes(chunk);
                        *dst = half::f16::from_bits(bits).to_f32();
                    }
                }
                other => bail!("unsupported tensor dtype {other:?} for '{}'", pt.name),
            }
        }
        if auto_upgrade_v2
            && skeleton.config.generation == ModelGeneration::V2
            && skeleton.config.v2_arch_version == 2
        {
            skeleton.upgrade_v2_arch_v2_to_v3()?;
        }
        Ok(skeleton)
    }
}
