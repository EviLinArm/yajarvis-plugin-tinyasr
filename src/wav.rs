#[cfg(test)]
use std::fs;
#[cfg(test)]
use std::path::Path;

pub const RATE: usize = 16_000;
#[cfg(test)]
const MAX_BYTES: u64 = 4 * 1024 * 1024;

#[cfg(test)]
pub fn read(path: &Path) -> Result<Vec<i16>, String> {
    let stat = fs::metadata(path).map_err(|e| format!("WAV: {e}"))?;
    if stat.len() > MAX_BYTES {
        return Err("WAV exceeds 4 MiB".into());
    }
    let bytes = fs::read(path).map_err(|e| format!("WAV: {e}"))?;
    parse(&bytes)
}

/// Restore usable levels in very quiet captured WAV only. Keep silence and near-zero
/// noise below the gate, and leave ordinary PCM untouched.
pub(crate) fn quiet_gain(pcm: &[u8], peak_limit: u16) -> f32 {
    const PEAK_TARGET: u16 = 640;
    let peak = samples(pcm).map(i16::unsigned_abs).max().unwrap_or(0);
    if !(24..peak_limit).contains(&peak) {
        return 1.0;
    }
    let squares: u64 = samples(pcm)
        .map(|sample| i64::from(sample).pow(2) as u64)
        .sum();
    if squares < 36 * (pcm.len() / 2) as u64 {
        return 1.0;
    }
    (f32::from(PEAK_TARGET) / f32::from(peak)).min(8.0)
}

fn u16_at(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([b[i], b[i + 1]])
}

fn u32_at(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]])
}

#[cfg(test)]
pub(crate) fn parse(b: &[u8]) -> Result<Vec<i16>, String> {
    Ok(samples(pcm_bytes(b)?).collect())
}

pub(crate) fn samples(pcm: &[u8]) -> impl Iterator<Item = i16> {
    pcm.chunks_exact(2)
        .map(|s| i16::from_le_bytes([s[0], s[1]]))
}

pub(crate) fn pcm_bytes(b: &[u8]) -> Result<&[u8], String> {
    if b.len() < 12 || &b[..4] != b"RIFF" || &b[8..12] != b"WAVE" {
        return Err("WAV: expected RIFF/WAVE header".into());
    }
    let end = (u32_at(b, 4) as usize)
        .checked_add(8)
        .ok_or("WAV: RIFF overflow")?;
    if !(12..=b.len()).contains(&end) {
        return Err("WAV: truncated RIFF".into());
    }
    let mut cursor = 12;
    let mut format = false;
    let mut data = None;
    while cursor < end {
        if end - cursor < 8 {
            return Err("WAV: truncated chunk header".into());
        }
        let n = u32_at(b, cursor + 4) as usize;
        let start = cursor + 8;
        let stop = start.checked_add(n).ok_or("WAV: chunk overflow")?;
        if stop > end {
            return Err("WAV: truncated chunk".into());
        }
        match &b[cursor..cursor + 4] {
            b"fmt " => {
                let f = &b[start..stop];
                if format
                    || f.len() < 16
                    || u16_at(f, 0) != 1
                    || u16_at(f, 2) != 1
                    || u32_at(f, 4) != RATE as u32
                    || u32_at(f, 8) != (RATE * 2) as u32
                    || u16_at(f, 12) != 2
                    || u16_at(f, 14) != 16
                {
                    return Err("WAV: requires mono PCM16 LE at 16000 Hz".into());
                }
                format = true;
            }
            b"data" if data.is_some() => return Err("WAV: multiple data chunks".into()),
            b"data" => data = Some(&b[start..stop]),
            _ => {}
        }
        cursor = stop + n % 2;
        if cursor > end {
            return Err("WAV: missing chunk padding".into());
        }
    }
    let data = data.ok_or("WAV: missing data")?;
    if !format || data.is_empty() || data.len() % 2 != 0 {
        return Err("WAV: missing format or incomplete PCM sample".into());
    }
    Ok(data)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> Vec<u8> {
        let mut b = b"RIFF\0\0\0\0WAVEJUNK\x01\0\0\0x\0fmt \x12\0\0\0".to_vec();
        b.extend([1, 0, 1, 0, 128, 62, 0, 0, 0, 125, 0, 0, 2, 0, 16, 0, 0, 0]);
        b.extend(b"data\x04\0\0\0\0\x80\xff\x7f");
        let n = (b.len() as u32 - 8).to_le_bytes();
        b[4..8].copy_from_slice(&n);
        b
    }

    #[test]
    fn ancillary_chunks_and_extended_format() {
        assert_eq!(parse(&fixture()).unwrap(), [i16::MIN, i16::MAX]);
    }

    #[test]
    fn gain_is_bounded_and_preserves_silence_and_normal_levels() {
        let gain = |pcm: &[i16], limit| {
            let bytes: Vec<_> = pcm.iter().flat_map(|sample| sample.to_le_bytes()).collect();
            quiet_gain(&bytes, limit)
        };
        assert_eq!(gain(&[0; 1600], 128), 1.0);
        assert_eq!(gain(&[2; 1600], 128), 1.0);
        assert_eq!(gain(&[24, -24], 128), 8.0);
        assert!(gain(&[127, -127], 128) > 1.0);
        assert_eq!(gain(&[128, -128], 128), 1.0);
        assert_eq!(gain(&[320, -320], 512), 2.0);
        assert_eq!(gain(&[16384, -16384], 512), 1.0);
    }

    #[test]
    fn damaged_wave_rejected() {
        let mut b = fixture();
        b[34] = 0;
        assert!(parse(&b).is_err());
        let mut b = fixture();
        b.pop();
        assert!(parse(&b).is_err());
    }
}
