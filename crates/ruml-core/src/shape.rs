//! Shape and dimension handling for tensors

use serde::{Deserialize, Serialize};
use std::fmt;

/// A dimension in a tensor shape (can be fixed or dynamic)
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Dimension {
    /// Fixed dimension with a known size
    Fixed(usize),
    /// Dynamic dimension (unknown at compile time)
    Dynamic,
    /// Named dynamic dimension (for batch size, sequence length, etc.)
    Named(String),
}

impl Dimension {
    /// Returns the size if this is a fixed dimension
    pub fn size(&self) -> Option<usize> {
        match self {
            Dimension::Fixed(size) => Some(*size),
            _ => None,
        }
    }

    /// Returns true if this dimension is fixed
    pub fn is_fixed(&self) -> bool {
        matches!(self, Dimension::Fixed(_))
    }

    /// Returns true if this dimension is dynamic
    pub fn is_dynamic(&self) -> bool {
        !self.is_fixed()
    }
}

impl fmt::Display for Dimension {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Dimension::Fixed(size) => write!(f, "{}", size),
            Dimension::Dynamic => write!(f, "?"),
            Dimension::Named(name) => write!(f, "{}", name),
        }
    }
}

impl From<usize> for Dimension {
    fn from(size: usize) -> Self {
        Dimension::Fixed(size)
    }
}

/// Shape of a tensor
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Shape {
    dims: Vec<Dimension>,
}

impl Shape {
    /// Creates a new shape from dimensions
    pub fn new(dims: Vec<Dimension>) -> Self {
        Self { dims }
    }

    /// Creates a scalar shape (0 dimensions)
    pub fn scalar() -> Self {
        Self { dims: vec![] }
    }

    /// Returns the number of dimensions (rank)
    pub fn rank(&self) -> usize {
        self.dims.len()
    }

    /// Returns the dimensions
    pub fn dims(&self) -> &[Dimension] {
        &self.dims
    }

    /// Returns true if all dimensions are fixed
    pub fn is_fixed(&self) -> bool {
        self.dims.iter().all(|d| d.is_fixed())
    }

    /// Returns the total number of elements if shape is fixed
    pub fn num_elements(&self) -> Option<usize> {
        if !self.is_fixed() {
            return None;
        }
        Some(self.dims.iter().map(|d| d.size().unwrap()).product())
    }

    /// Returns true if this is a scalar
    pub fn is_scalar(&self) -> bool {
        self.dims.is_empty()
    }

    /// Returns true if this is a vector (1D)
    pub fn is_vector(&self) -> bool {
        self.dims.len() == 1
    }

    /// Returns true if this is a matrix (2D)
    pub fn is_matrix(&self) -> bool {
        self.dims.len() == 2
    }

    /// Broadcasts this shape with another shape
    pub fn broadcast_with(&self, other: &Shape) -> crate::Result<Shape> {
        let max_rank = self.rank().max(other.rank());
        let mut result = Vec::with_capacity(max_rank);

        for i in 0..max_rank {
            let dim1 = self.dims.get(self.rank().saturating_sub(max_rank - i));
            let dim2 = other.dims.get(other.rank().saturating_sub(max_rank - i));

            let broadcast_dim = match (dim1, dim2) {
                (None, Some(d)) | (Some(d), None) => d.clone(),
                (Some(Dimension::Fixed(1)), Some(d)) | (Some(d), Some(Dimension::Fixed(1))) => {
                    d.clone()
                }
                (Some(d1), Some(d2)) if d1 == d2 => d1.clone(),
                (Some(d1), Some(d2)) => {
                    return Err(crate::Error::InvalidShape(format!(
                        "Cannot broadcast dimensions {} and {}",
                        d1, d2
                    )))
                }
                (None, None) => unreachable!(),
            };

            result.push(broadcast_dim);
        }

        Ok(Shape::new(result))
    }
}

impl fmt::Display for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[")?;
        for (i, dim) in self.dims.iter().enumerate() {
            if i > 0 {
                write!(f, ", ")?;
            }
            write!(f, "{}", dim)?;
        }
        write!(f, "]")
    }
}

impl<const N: usize> From<[usize; N]> for Shape {
    fn from(dims: [usize; N]) -> Self {
        Shape::new(dims.iter().map(|&d| Dimension::Fixed(d)).collect())
    }
}

impl From<Vec<usize>> for Shape {
    fn from(dims: Vec<usize>) -> Self {
        Shape::new(dims.into_iter().map(Dimension::Fixed).collect())
    }
}
