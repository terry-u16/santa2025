use std::arch::x86_64::{__m256d, _mm256_load_pd, _mm256_store_pd};

pub const AVX2_F64_W: usize = 4;

/// 32byte境界にアライン
#[repr(align(32))]
#[derive(Debug, Clone, Copy, Default, PartialEq, PartialOrd)]
pub struct AlignedF64(pub [f64; AVX2_F64_W]);

impl AlignedF64 {
    pub const ZERO: Self = Self([0.0; AVX2_F64_W]);

    pub fn load(&self) -> __m256d {
        unsafe { _mm256_load_pd(self.0.as_ptr()) }
    }

    pub fn store(&mut self, x: __m256d) {
        unsafe { _mm256_store_pd(self.0.as_mut_ptr(), x) }
    }
}

impl From<__m256d> for AlignedF64 {
    fn from(x: __m256d) -> Self {
        let mut ret = Self([0.0; AVX2_F64_W]);
        ret.store(x);
        ret
    }
}

impl Into<__m256d> for AlignedF64 {
    fn into(self) -> __m256d {
        self.load()
    }
}
