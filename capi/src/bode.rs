//! rrc_bode.h: Bode data (roadrunner_nitro::rr::RoadRunner::bode) through the C API. Errors go to getLastError and
//! no panic crosses the FFI boundary (api::run).
use crate::api::{inst, run, st};
use crate::types::*;
use libc::{c_char, c_int};
use std::ptr::null_mut;

#[no_mangle]
pub unsafe extern "C" fn bodeRun(rr: RRHandle, input: *const c_char, output: *const c_char, fmin: f64, fmax: f64,
                                 points: c_int, hz: bool, unstable: *mut c_int) -> *mut RRDoubleMatrix {
    run(null_mut(), || {
        if points < 2 { return Err("Bode plot: at least two frequencies".to_string()); }
        let b = inst(rr)?.rr.bode(&st(input)?, &[st(output)?], fmin, fmax, points as usize, hz)?;
        if !unstable.is_null() { unstable.write(b.unstable as c_int); }
        let np = b.frequency.len();
        let mut data = Vec::with_capacity(np * 4);
        for i in 0..np {
            data.extend([b.frequency[i], b.magnitude[0][i], b.magnitude_db[0][i], b.phase[0][i]]);
        }
        Ok(matrix(np, 4, &data))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{createRRInstance, freeRRInstance, getLastError, loadSBML};
    use crate::utilities::freeMatrix;
    use std::ffi::{CStr, CString};

    fn c(s: &str) -> CString { CString::new(s).unwrap() }
    unsafe fn err() -> String { CStr::from_ptr(getLastError()).to_string_lossy().into_owned() }

    #[test]
    fn first_order_lag_through_c() {
        unsafe {
            let rr = createRRInstance();
            let sbml = antimony::sbml::write_sbml(&antimony::parse("J0: $X -> S1; k0*X; J1: S1 -> ; k1*S1; X = 2; k0 = 0.5; k1 = 0.3; S1 = 1").document);
            assert!(loadSBML(rr, c(&sbml).as_ptr()), "{}", err());
            let mut unstable = -1;
            let m = bodeRun(rr, c("k0").as_ptr(), c("S1").as_ptr(), 0.03, 3.0, 3, false, &mut unstable);
            assert!(!m.is_null(), "{}", err());
            assert_eq!(((*m).RSize, (*m).CSize, unstable), (3, 4, 0));
            for i in 0..3 {
                let row = std::slice::from_raw_parts((*m).Data.add(i * 4), 4);
                let w = 0.03 * 10f64.powi(i as i32); // 0.03, 0.3, 3
                let (re, im) = (0.3 / (w * w + 0.09) * 2.0, -w / (w * w + 0.09) * 2.0); // 2 / (iw + 0.3)
                assert!((row[0] - w).abs() < 1e-12 * w);
                assert!((row[1] - re.hypot(im)).abs() < 1e-12 * row[1]);
                assert!((row[2] - 20.0 * row[1].log10()).abs() < 1e-10);
                assert!((row[3] - im.atan2(re).to_degrees()).abs() < 1e-10);
            }
            freeMatrix(m);
            assert!(bodeRun(rr, c("k0").as_ptr(), c("nope").as_ptr(), 0.0, 0.0, 10, false, null_mut()).is_null());
            assert!(err().contains("not a floating species or reaction"), "{}", err());
            assert!(bodeRun(rr, c("k0").as_ptr(), c("S1").as_ptr(), 0.0, 0.0, 1, false, null_mut()).is_null());
            freeRRInstance(rr);
        }
    }
}
