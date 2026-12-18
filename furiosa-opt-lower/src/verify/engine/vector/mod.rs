//! Vector-engine verifications, mirroring `furiosa-opt-std/src/engine/vector`.

mod cast;
mod operand;
mod tensor;

pub use cast::{VectorCastError, VectorCastInput, VectorCastKind, config_vector_cast};
pub use operand::{UnreadableCause, VrfOperandError, VrfStreamInput, VrfTagError, config_vrf_operand, config_vrf_tag};
pub use tensor::{
    ReduceLabelInput, VectorError, VectorIntraSliceUnzipInput, VectorNarrowSplitInput, VectorNarrowTrimInput,
    VectorWidenConcatInput, VectorWidenPadInput, config_reduce_label, config_vector_intra_slice_unzip,
    config_vector_narrow_split, config_vector_narrow_trim, config_vector_widen_concat, config_vector_widen_pad,
};
