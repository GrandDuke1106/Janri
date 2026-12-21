//! Native `.safetensors` serialization & deserialization (`FP32` and `BF16` storage formats)
//! with embedded `OBS_SPEC_VERSION` and `ModelConfig` metadata validation.

use crate::config::{ModelConfig, ModelGeneration};
use crate::params::JanriWeights;
use anyhow::{Context, Result, bail};
use half::bf16;
use janri_obs::OBS_SPEC_VERSION;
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

impl JanriWeights {
    /// Serialize weights directly into an in-memory `.safetensors` byte buffer (`FP32` or `BF16`,
    /// optionally stripping `v2.oracle_critic.*` for inference/deployment).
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
                    let mut bytes = Vec::with_capacity(pt.data.len() * 2);
                    for &v in &pt.data {
                        let b = bf16::from_f32(v).to_bits();
                        bytes.extend_from_slice(&b.to_le_bytes());
                    }
                    raw_buffers.push((pt.name.clone(), pt.shape.clone(), Dtype::BF16, bytes));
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

    /// Save weights to a `.safetensors` file (optionally stripping `v2.oracle_critic.*` for deployment).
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

    /// Load `JanriWeights` (`Janri v1` or `Janri v2`) natively from a `.safetensors` file.
    pub fn load_safetensors(path: &Path) -> Result<Self> {
        let bytes =
            std::fs::read(path).with_context(|| format!("failed to read {}", path.display()))?;
        Self::load_safetensors_from_bytes(&bytes)
    }

    pub fn load_safetensors_from_bytes(bytes: &[u8]) -> Result<Self> {
        let (_, header_meta) = SafeTensors::read_metadata(bytes)
            .context("failed to parse safetensors metadata header")?;
        let meta_map = header_meta
            .metadata()
            .as_ref()
            .context("missing __metadata__ in Janri .safetensors file")?;

        if let Some(spec) = meta_map.get("obs_spec")
            && spec != OBS_SPEC_VERSION
        {
            bail!(
                "observation spec mismatch: checkpoint has '{spec}', runtime expects '{OBS_SPEC_VERSION}'"
            );
        }

        let cfg_str = meta_map
            .get("model_config")
            .context("missing 'model_config' in .safetensors metadata")?;
        let config: ModelConfig =
            serde_json::from_str(cfg_str).context("invalid 'model_config' JSON in .safetensors")?;
        if config.generation == ModelGeneration::V2 && !config.is_ftt_v2 {
            bail!(
                "pre-FTT legacy v2 checkpoint format is retired; load `janri_v1_ppo.safetensors` (`v1`) or a `Janri v2` FTT checkpoint"
            );
        }

        let st = SafeTensors::deserialize(bytes).context("invalid safetensors payload")?;

        // Seamlessly upgrade pre-temporal `Janri v2` `Q_oracle` checkpoints (which carry `ftt.q_oracle.in_tile.weight`
        // and `spatial` / `ffn` / `readout` tensors, missing only the new `ftt.q_oracle.blocks.*.temporal.*` sublayers):
        // preserves 100% of `48.15M` Actor/TableValue/PubValue/Aux weights AND existing `Q_oracle` weights while
        // zero-initializing `temporal.output.weight` so step-0 forward predictions are bit-identical!
        let upgrading_legacy_non_temporal_oracle = config.generation == ModelGeneration::V2
            && config.has_oracle_critic
            && st.tensor("ftt.q_oracle.in_tile.weight").is_ok()
            && st
                .tensor("ftt.q_oracle.blocks.0.temporal.qkv.weight")
                .is_err();

        // Build canonical skeleton to guarantee exact deterministic parameter ordering!
        let mut skeleton = Self::init(
            config,
            if upgrading_legacy_non_temporal_oracle {
                2026_0684
            } else {
                0
            },
        );
        for pt in &mut skeleton.tensors {
            let view = match st.tensor(&pt.name) {
                Ok(v) => v,
                Err(_)
                    if upgrading_legacy_non_temporal_oracle
                        && pt.name.starts_with("ftt.q_oracle.blocks.")
                        && pt.name.contains(".temporal.") =>
                {
                    if pt.name.ends_with(".temporal.output.weight") {
                        pt.data.fill(0.0);
                    }
                    continue;
                }
                Err(e) => {
                    return Err(e)
                        .with_context(|| format!("missing tensor '{}' in .safetensors", pt.name));
                }
            };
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
        Ok(skeleton)
    }
}
