use core::fmt;
use vstd::prelude::*;

verus! {

#[cfg_attr(verus_only, verifier::allow(autoderive_clone_without_spec))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LpcodecError {
    TruncatedInput,
    InvalidHeader(&'static str),
    InvalidConfig(&'static str),
    ShapeMismatch { expected: usize, actual: usize },
    ElementLimitExceeded { requested: usize, limit: usize },
    UnsupportedDtype,
}

} // verus!

impl fmt::Display for LpcodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TruncatedInput => write!(f, "truncated bitstream"),
            Self::InvalidHeader(msg) => write!(f, "invalid header: {msg}"),
            Self::InvalidConfig(msg) => write!(f, "invalid config: {msg}"),
            Self::ShapeMismatch { expected, actual } => {
                write!(f, "shape element count mismatch: expected {expected}, got {actual}")
            }
            Self::ElementLimitExceeded { requested, limit } => {
                write!(f, "decoded element count {requested} exceeds limit {limit}")
            }
            Self::UnsupportedDtype => write!(f, "unsupported dtype"),
        }
    }
}

impl std::error::Error for LpcodecError {}
