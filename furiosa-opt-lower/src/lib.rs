//! Furiosa-opt lowering engines.
//!
//! Two kinds of function live here. The lowering *algorithms* (`config_transpose`, `config_fetch`, …)
//! are thin safe wrappers over the prebuilt, hidden `furiosa-opt-lower-impl` static library: the
//! resolved results cross the `extern "C-unwind"` boundary as [`furiosa_opt_lower_types`] StableAbi
//! values, and each wrapper converts back to a plain `Result`. The engine *verifications* (the
//! `config_*` in [`verify`]) are published in full: they state the DSL contract in pure
//! `furiosa_mapping` terms, with no hidden algorithm. Both the frontend (`furiosa-opt-std`) and the IR
//! backend call all of these.

pub use furiosa_opt_lower_types::{
    COMMIT_VALID_PACKET_SIZES, CommitError, DivideError, DivideTerm, FETCH_BASE_BYTES, FETCH_VALID_CLUSTER_SIZES,
    FETCH_VALID_SLICE_SIZES, FactorLeaf, FetchBaseError, FetchError, MAX_SEQUENCER_ENTRIES, PadError, RelaxedDivision,
    StreamSequencerConfig, SwitchAxis, SwitchConfig, SwitchError, SwitchFrame, TileError, TransposeConfig,
    TransposeError,
};

mod lowering;
mod sys;
mod verify;
pub use lowering::*;
pub use verify::{
    BITS_PER_BYTE, ClusterPlacement, CollectError, CollectInput, CommitCastError, CommitCastInput, CommitCastKind,
    CommitSliceError, CommitSliceInput, CommitTrimError, CommitTrimInput, ContractLaneError, ContractLaneInput,
    ContractPacketError, ContractPacketInput, ContractTimeError, ContractTimeInput, DM_WRITE_ALIGN_BYTES, DmPlacement,
    ElementSizeError, FLIT_BYTES, FetchContext, FetchDimensionsInput, FetchLiftDimension, FetchLiftError,
    FetchLiftInput, FetchVolumeError, FilterError, FilterInput, GatherMappingError, GatherPayload,
    GatherValidationError, IndexChipError, IndexDomainError, IndexPaddingError, IndexPlacement, LaneMode,
    ReduceLabelInput, SPM_BYTES_PER_PE, ScatterPayload, ScatterValidationError, SliceError, SlicePatternError,
    SlicePlan, SliceRequest, SpmIndexSourceError, SpmPlacement, SpmPositionsPeError, SpmScalarPeError,
    SramRedistributeEntry, StreamAdapterError, StreamAdapterInput, StreamPackets, TEMPORAL_ACCUMULATOR_COLS,
    ToTrfError, ToTrfInput, ToVrfError, ToVrfInput, UnreadableCause, VRF_BYTES, VRF_CACHE_BYTES, VectorCastError,
    VectorCastInput, VectorCastKind, VectorError, VectorIntraSliceUnzipInput, VectorNarrowSplitInput,
    VectorNarrowTrimInput, VectorWidenConcatInput, VectorWidenPadInput, VrfOperandError, VrfStreamInput, VrfTagError,
    commit_skipped_slices, config_collect, config_commit_cast, config_commit_slice, config_commit_trim,
    config_contract_lane, config_contract_packet, config_contract_time, config_fetch_dimensions, config_fetch_lift,
    config_fetch_volume, config_filter_by_bitmap, config_filter_by_tag, config_outermost_dm_slice, config_reduce_label,
    config_slice, config_stream_adapter, config_to_trf, config_to_vrf, config_vector_cast,
    config_vector_intra_slice_unzip, config_vector_narrow_split, config_vector_narrow_trim, config_vector_widen_concat,
    config_vector_widen_pad, config_vrf_operand, config_vrf_tag, gather_payload, scatter_payload,
    validate_chip_shuffle, validate_gather_output, validate_gather_payload, validate_index_chip,
    validate_scatter_payload, validate_scatter_updates, validate_slice_indices, validate_spm_scalar_pe,
    validate_sram_redistribution, verify_trf_allocation,
};
