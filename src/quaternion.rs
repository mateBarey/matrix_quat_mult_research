use bytemuck::{Pod, Zeroable};
use std::ops::{Index, IndexMut};

// ───────────────────────────────────────────────────────────────
// 🔷 HAMILTON QUATERNION SCALAR
// ───────────────────────────────────────────────────────────────
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct Quat(pub [f32; 4]); // [w, x, y, z]

impl Quat {
    #[inline] pub const fn new(w: f32, x: f32, y: f32, z: f32) -> Self { Self([w, x, y, z]) }
    #[inline] pub const fn zero() -> Self { Self([0.0; 4]) }
    #[inline] pub const fn one() -> Self { Self([1.0, 0.0, 0.0, 0.0]) }
    #[inline] pub fn w(&self) -> f32 { self.0[0] }
    #[inline] pub fn x(&self) -> f32 { self.0[1] }
    #[inline] pub fn y(&self) -> f32 { self.0[2] }
    #[inline] pub fn z(&self) -> f32 { self.0[3] }
    
    #[inline] pub fn norm(&self) -> f32 { self.0.iter().map(|v| v * v).sum::<f32>().sqrt() }
    #[inline] pub fn normalize(&self) -> Self {
        let n = self.norm().max(1e-8);
        Self(self.0.map(|v| v / n))
    }
    #[inline] pub fn conjugate(&self) -> Self {
        Self([self.0[0], -self.0[1], -self.0[2], -self.0[3]])
    }
    
    #[inline] pub fn left_mul(&self, q: &Quat) -> Quat {
        let [w1,x1,y1,z1] = self.0; let [w2,x2,y2,z2] = q.0;
        Quat([w1*w2 - x1*x2 - y1*y2 - z1*z2,
              w1*x2 + x1*w2 + y1*z2 - z1*y2,
              w1*y2 - x1*z2 + y1*w2 + z1*x2,
              w1*z2 + x1*y2 - y1*x2 + z1*w2])
    }
    #[inline] pub fn right_mul(&self, q: &Quat) -> Quat {
        let [w1,x1,y1,z1] = q.0; let [w2,x2,y2,z2] = self.0;
        Quat([w1*w2 - x1*x2 - y1*y2 - z1*z2,
              w1*x2 + x1*w2 + y1*z2 - z1*y2,
              w1*y2 - x1*z2 + y1*w2 + z1*x2,
              w1*z2 + x1*y2 - y1*x2 + z1*w2])
    }
    #[inline] pub fn as_array(&self) -> [f32; 4] { self.0 }
    #[inline] pub fn from_array(a: [f32; 4]) -> Self { Self(a) }
}

// ───────────────────────────────────────────────────────────────
// 🔷 QUATERNION VECTOR (1D, explicit length)
// ───────────────────────────────────────────────────────────────
#[derive(Clone, Debug)]
pub struct QuatVector {
    data: Vec<Quat>,
    pub len: usize,
}

impl QuatVector {
    #[inline] pub fn new(data: Vec<Quat>) -> Self {
        let len = data.len();
        Self { data, len }
    }
    #[inline] pub fn zeros(len: usize) -> Self {
        Self { data: vec![Quat::zero(); len], len }
    }
    #[inline] pub fn get(&self, idx: usize) -> Option<&Quat> {
        self.data.get(idx)
    }
    #[inline] pub fn as_slice(&self) -> &[Quat] { &self.data }
    #[inline] pub fn conjugate_all(&self) -> Self {
        Self {
            data: self.data.iter().map(|q| q.conjugate()).collect(),
            len: self.len,
        }
    }
    #[inline] pub fn unpack_to_real(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.len * 4);
        for q in &self.data { out.extend_from_slice(&q.0); }
        out
    }
}

impl Index<usize> for QuatVector {
    type Output = Quat;
    #[inline] fn index(&self, idx: usize) -> &Self::Output { &self.data[idx] }
}
impl IndexMut<usize> for QuatVector {
    #[inline] fn index_mut(&mut self, idx: usize) -> &mut Self::Output { &mut self.data[idx] }
}

// ───────────────────────────────────────────────────────────────
// 🔷 QUATERNION MATRIX 2D (True 2D structure, row-major)
// ───────────────────────────────────────────────────────────────
#[derive(Clone, Debug)]
pub struct QuatMatrix2D {
    pub data: Vec<Quat>,           // Row-major: data[row * cols + col]
    pub rows: usize,
    pub cols: usize,               // Packed columns = ceil(original_cols / 4)
    pub original_cols: usize,      // For unpacking verification
}

impl QuatMatrix2D {
    /// Pack real matrix ℝ^{rows × original_cols} → ℍ^{rows × packed_cols}
    pub fn pack_real(real: &[f32], rows: usize, original_cols: usize) -> Self {
        let packed_cols = (original_cols + 3) / 4;
        let expected = rows * original_cols;
        assert_eq!(real.len(), expected, "Data length mismatch: expected {}, got {}", expected, real.len());
        
        let data: Vec<Quat> = (0..rows).flat_map(|r| {
            (0..packed_cols).map(move |pc| {
                let base = r * original_cols + pc * 4;
                let w = real.get(base).copied().unwrap_or(0.0);
                let x = real.get(base+1).copied().unwrap_or(0.0);
                let y = real.get(base+2).copied().unwrap_or(0.0);
                let z = real.get(base+3).copied().unwrap_or(0.0);
                Quat::new(w, x, y, z)
            })
        }).collect();
        
        Self { data, rows, cols: packed_cols, original_cols }
    }
    
    /// Constructor for manual building (e.g., cell-wise output)
    pub fn from_parts(data: Vec<Quat>, rows: usize, cols: usize, original_cols: usize) -> Self {
        Self { data, rows, cols, original_cols }
    }
    
    #[inline] pub fn get(&self, row: usize, col: usize) -> Option<&Quat> {
        if row < self.rows && col < self.cols {
            self.data.get(row * self.cols + col)
        } else { None }
    }
    
    #[inline] pub fn get_mut(&mut self, row: usize, col: usize) -> Option<&mut Quat> {
        if row < self.rows && col < self.cols {
            self.data.get_mut(row * self.cols + col)
        } else { None }
    }
    
    #[inline] pub fn as_slice(&self) -> &[Quat] { &self.data }
    
    // V1.0: REMOVED _elem_q parameter - was hardcoded garbage
    pub fn apply_canonical(
        &self, 
        x: &QuatVector, 
        form: CanonicalForm, 
        sum_rows: bool,  // V1.0: REMOVED _elem_q parameter
    ) -> QuatResult {
        assert_eq!(x.len, self.cols, "Input vector length {} != matrix cols {}", x.len, self.cols);
        
        if sum_rows {
            let result: Vec<Quat> = (0..self.rows).map(|r| {
                let mut acc = Quat::zero();
                for c in 0..self.cols {
                    let q_ij = self.data[r * self.cols + c];
                    // V1.0: REMOVED _elem_q from apply call
                    let prod = form.apply(&q_ij, &x[c]);
                    acc = Quat([acc.0[0]+prod.0[0], acc.0[1]+prod.0[1], acc.0[2]+prod.0[2], acc.0[3]+prod.0[3]]);
                }
                acc
            }).collect();
            QuatResult::Vector(QuatVector::new(result))
        } else {
            let mut result_data = Vec::with_capacity(self.rows * self.cols);
            for r in 0..self.rows {
                for c in 0..self.cols {
                    let q_ij = self.data[r * self.cols + c];
                    // V1.0: REMOVED _elem_q from apply call
                    let prod = form.apply(&q_ij, &x[c]);
                    result_data.push(prod);
                }
            }
            QuatResult::Matrix(QuatMatrix2D::from_parts(result_data, self.rows, self.cols, self.cols * 4))
        }
    }
    
    pub fn unpack_to_real(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.rows * self.original_cols);
        for r in 0..self.rows {
            for pc in 0..self.cols {
                let q = self.data[r * self.cols + pc];
                let start = r * self.original_cols + pc * 4;
                let end = (start + 4).min((r + 1) * self.original_cols);
                for (i, &v) in q.0.iter().enumerate() {
                    if start + i < end { out.push(v); }
                }
            }
        }
        out
    }
    
    #[inline] pub fn shape(&self) -> (usize, usize) { (self.rows, self.cols) }
}

// ───────────────────────────────────────────────────────────────
// 🔷 RESULT TYPE
// ───────────────────────────────────────────────────────────────
#[derive(Clone, Debug)]
pub enum QuatResult {
    Vector(QuatVector),
    Matrix(QuatMatrix2D),
}

impl QuatResult {
    pub fn unpack_to_real(&self) -> Vec<f32> {
        match self {
            Self::Vector(v) => v.unpack_to_real(),
            Self::Matrix(m) => m.unpack_to_real(),
        }
    }
    pub fn as_vector(&self) -> Option<&QuatVector> {
        if let Self::Vector(v) = self { Some(v) } else { None }
    }
    pub fn as_matrix(&self) -> Option<&QuatMatrix2D> {
        if let Self::Matrix(m) = self { Some(m) } else { None }
    }
}

// ───────────────────────────────────────────────────────────────
// 🔷 CANONICAL FORMS (Fixed: UpperCamelCase)
// ───────────────────────────────────────────────────────────────
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CanonicalForm {
    Qx1,          // y = Q ⊗ x  (left multiply)
    X1Q,          // y = x ⊗ Q  (right multiply)
    X1BarQ,       // y = x̄ ⊗ Q
    Qx1Bar,       // y = Q ⊗ x̄
    X1BarQx1,     // y = x̄ ⊗ Q ⊗ x  (sandwich)
    X1Qx1Bar,     // y = x ⊗ Q ⊗ x̄  (inverse sandwich)
}

impl CanonicalForm {
    pub fn all() -> &'static [Self] {
        &[Self::Qx1, Self::X1Q, Self::X1BarQ, Self::Qx1Bar, Self::X1BarQx1, Self::X1Qx1Bar]
    }
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Qx1 => "Qx1", Self::X1Q => "X1Q", Self::X1BarQ => "X1BarQ",
            Self::Qx1Bar => "Qx1Bar", Self::X1BarQx1 => "X1BarQx1", Self::X1Qx1Bar => "X1Qx1Bar",
        }
    }
    
    // V1.0: REMOVED _elem_q parameter - was hardcoded garbage
    #[inline]
    pub fn apply(&self, q_mat: &Quat, x_in: &Quat) -> Quat {
        match self {
            Self::Qx1 => q_mat.left_mul(x_in),
            Self::X1Q => x_in.left_mul(q_mat),
            Self::X1BarQ => x_in.conjugate().left_mul(q_mat),
            Self::Qx1Bar => q_mat.left_mul(&x_in.conjugate()),
            Self::X1BarQx1 => x_in.conjugate().left_mul(q_mat).right_mul(x_in),
            Self::X1Qx1Bar => x_in.left_mul(q_mat).right_mul(&x_in.conjugate()),
        }
    }
}

// ───────────────────────────────────────────────────────────────
// 🧪 INTEGRATION TESTS (Ad-hoc, covering all cases)
// ───────────────────────────────────────────────────────────────
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_4x4_pack_unpack_roundtrip() {
        let real = (0..16).map(|i| i as f32).collect::<Vec<_>>();
        let qm = QuatMatrix2D::pack_real(&real, 4, 4);
        assert_eq!(qm.rows, 4);
        assert_eq!(qm.cols, 1);
        let unpacked = qm.unpack_to_real();
        assert_eq!(unpacked, real);
    }

    #[test]
    fn test_2x2_pack_with_padding() {
        let real = vec![1.0, 2.0, 3.0, 4.0];
        let qm = QuatMatrix2D::pack_real(&real, 2, 2);
        assert_eq!(qm.cols, 1);
        assert_eq!(qm.get(0, 0).unwrap(), &Quat::new(1.0, 2.0, 0.0, 0.0));
        assert_eq!(qm.get(1, 0).unwrap(), &Quat::new(3.0, 4.0, 0.0, 0.0));
        let unpacked = qm.unpack_to_real();
        assert_eq!(unpacked, real);
    }

    #[test]
    fn test_10x10_pack_partial_padding() {
        let real = (0..100).map(|i| i as f32).collect::<Vec<_>>();
        let qm = QuatMatrix2D::pack_real(&real, 10, 10);
        assert_eq!(qm.cols, 3);
        assert_eq!(qm.get(0, 0).unwrap(), &Quat::new(0.0, 1.0, 2.0, 3.0));
        assert_eq!(qm.get(0, 1).unwrap(), &Quat::new(4.0, 5.0, 6.0, 7.0));
        assert_eq!(qm.get(0, 2).unwrap(), &Quat::new(8.0, 9.0, 0.0, 0.0));
        let unpacked = qm.unpack_to_real();
        assert_eq!(unpacked.len(), 100);
        for (i, &v) in unpacked.iter().enumerate() {
            assert!((v - i as f32).abs() < 1e-5);
        }
    }

    #[test]
    fn test_canonical_forms_distinct() {
        let real = vec![1.0, 2.0, 3.0, 4.0];
        let qm = QuatMatrix2D::pack_real(&real, 2, 2);
        let x = QuatVector::new(vec![Quat::new(1.0, 1.0, 0.0, 0.0)]);
        
        let mut results = Vec::new();
        for form in CanonicalForm::all() {
            // V1.0: UPDATED call - removed _elem_q
            let res = qm.apply_canonical(&x, *form, true);
            if let QuatResult::Vector(v) = res {
                results.push((form, v[0]));
            }
        }
        for i in 0..results.len() {
            for j in (i+1)..results.len() {
                let diff = (results[i].1.0[0] - results[j].1.0[0]).abs()
                         + (results[i].1.0[1] - results[j].1.0[1]).abs()
                         + (results[i].1.0[2] - results[j].1.0[2]).abs()
                         + (results[i].1.0[3] - results[j].1.0[3]).abs();
                assert!(diff > 1e-3, "Forms {:?} and {:?} produced identical output", results[i].0, results[j].0);
            }
        }
    }

    #[test]
    fn test_optional_summation() {
        let real = vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let qm = QuatMatrix2D::pack_real(&real, 2, 4);
        let x = QuatVector::new(vec![Quat::one(), Quat::new(0.0, 1.0, 0.0, 0.0)]);
        
        // V1.0: UPDATED calls - removed _elem_q
        let summed = qm.apply_canonical(&x, CanonicalForm::Qx1, true);
        assert!(matches!(summed, QuatResult::Vector(_)));
        
        let cellwise = qm.apply_canonical(&x, CanonicalForm::Qx1, false);
        assert!(matches!(cellwise, QuatResult::Matrix(_)));
        if let QuatResult::Matrix(m) = cellwise {
            assert_eq!(m.shape(), (2, 2));
        }
    }
}