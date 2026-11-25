//! Minimal JSON reader (enough for the seam-state strings and the reference frame list).
//! *[draft -- AI-written, pending review]*

#[derive(Debug, Clone, PartialEq)]
pub enum J {
    Null,
    Bool(bool),
    Num(f64),
    Str(Vec<u8>),
    Arr(Vec<J>),
    Obj(Vec<(Vec<u8>, J)>),
}

impl J {
    pub fn get(&self, k: &str) -> Option<&J> {
        match self {
            J::Obj(v) => v.iter().find(|(kk, _)| kk.as_slice() == k.as_bytes()).map(|(_, x)| x),
            _ => None,
        }
    }
    pub fn arr(&self) -> Option<&Vec<J>> {
        match self {
            J::Arr(v) => Some(v),
            _ => None,
        }
    }
    pub fn num(&self) -> Option<f64> {
        match self {
            J::Num(x) => Some(*x),
            _ => None,
        }
    }
    /// an integer-valued number in the exactly representable range
    pub fn int(&self) -> Option<i64> {
        match self {
            J::Num(x) if x.is_finite() && *x == x.trunc() && x.abs() <= 9007199254740991.0 => Some(*x as i64),
            _ => None,
        }
    }
    pub fn str(&self) -> Option<&[u8]> {
        match self {
            J::Str(s) => Some(s),
            _ => None,
        }
    }
}

pub fn parse(s: &[u8]) -> Result<J, String> {
    let mut p = P { s, i: 0 };
    p.ws();
    let v = p.val(0)?;
    p.ws();
    if p.i != s.len() {
        return Err("trailing".into());
    }
    Ok(v)
}

struct P<'a> {
    s: &'a [u8],
    i: usize,
}

impl<'a> P<'a> {
    fn ws(&mut self) {
        while self.i < self.s.len() && matches!(self.s[self.i], b' ' | b'\t' | b'\n' | b'\r') {
            self.i += 1;
        }
    }
    fn peek(&self) -> Option<u8> {
        self.s.get(self.i).copied()
    }
    fn lit(&mut self, w: &[u8]) -> Result<(), String> {
        if self.s[self.i..].starts_with(w) {
            self.i += w.len();
            Ok(())
        } else {
            Err("bad literal".into())
        }
    }
    fn val(&mut self, depth: usize) -> Result<J, String> {
        if depth > 64 {
            return Err("too deep".into());
        }
        match self.peek() {
            None => Err("eof".into()),
            Some(b'n') => self.lit(b"null").map(|_| J::Null),
            Some(b't') => self.lit(b"true").map(|_| J::Bool(true)),
            Some(b'f') => self.lit(b"false").map(|_| J::Bool(false)),
            Some(b'"') => self.string().map(J::Str),
            Some(b'[') => {
                self.i += 1;
                let mut v = Vec::new();
                self.ws();
                if self.peek() == Some(b']') {
                    self.i += 1;
                    return Ok(J::Arr(v));
                }
                loop {
                    self.ws();
                    v.push(self.val(depth + 1)?);
                    self.ws();
                    match self.peek() {
                        Some(b',') => self.i += 1,
                        Some(b']') => {
                            self.i += 1;
                            return Ok(J::Arr(v));
                        }
                        _ => return Err("array".into()),
                    }
                }
            }
            Some(b'{') => {
                self.i += 1;
                let mut v = Vec::new();
                self.ws();
                if self.peek() == Some(b'}') {
                    self.i += 1;
                    return Ok(J::Obj(v));
                }
                loop {
                    self.ws();
                    let k = self.string()?;
                    self.ws();
                    if self.peek() != Some(b':') {
                        return Err("colon".into());
                    }
                    self.i += 1;
                    self.ws();
                    let x = self.val(depth + 1)?;
                    // JSON.parse: a repeated key keeps the last value
                    if let Some(e) = v.iter_mut().find(|(kk, _): &&mut (Vec<u8>, J)| *kk == k) {
                        e.1 = x;
                    } else {
                        v.push((k, x));
                    }
                    self.ws();
                    match self.peek() {
                        Some(b',') => self.i += 1,
                        Some(b'}') => {
                            self.i += 1;
                            return Ok(J::Obj(v));
                        }
                        _ => return Err("object".into()),
                    }
                }
            }
            Some(_) => self.number(),
        }
    }
    fn string(&mut self) -> Result<Vec<u8>, String> {
        if self.peek() != Some(b'"') {
            return Err("string".into());
        }
        self.i += 1;
        let mut out = Vec::new();
        loop {
            let c = *self.s.get(self.i).ok_or("eof in string")?;
            self.i += 1;
            match c {
                b'"' => return Ok(out),
                b'\\' => {
                    let e = *self.s.get(self.i).ok_or("eof")?;
                    self.i += 1;
                    match e {
                        b'"' => out.push(b'"'),
                        b'\\' => out.push(b'\\'),
                        b'/' => out.push(b'/'),
                        b'b' => out.push(8),
                        b'f' => out.push(12),
                        b'n' => out.push(10),
                        b'r' => out.push(13),
                        b't' => out.push(9),
                        b'u' => {
                            let h = self.s.get(self.i..self.i + 4).ok_or("eof")?;
                            let cp = u32::from_str_radix(std::str::from_utf8(h).map_err(|_| "hex")?, 16).map_err(|_| "hex")?;
                            self.i += 4;
                            // names are latin-1 byte strings: only code points < 256 are kept as bytes
                            if cp < 256 {
                                out.push(cp as u8);
                            } else {
                                return Err("non-latin1 escape".into());
                            }
                        }
                        _ => return Err("escape".into()),
                    }
                }
                c if c < 0x20 => return Err("control char".into()),
                c => out.push(c),
            }
        }
    }
    fn number(&mut self) -> Result<J, String> {
        let st = self.i;
        while self.i < self.s.len() && matches!(self.s[self.i], b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9') {
            self.i += 1;
        }
        let t = std::str::from_utf8(&self.s[st..self.i]).map_err(|_| "num")?;
        t.parse::<f64>().map(J::Num).map_err(|_| format!("num {t}"))
    }
}

/// JSON.stringify for a byte string (latin-1 bytes; the names here are ASCII)
pub fn write_str(out: &mut String, s: &[u8]) {
    out.push('"');
    for &c in s {
        match c {
            b'"' => out.push_str("\\\""),
            b'\\' => out.push_str("\\\\"),
            8 => out.push_str("\\b"),
            12 => out.push_str("\\f"),
            10 => out.push_str("\\n"),
            13 => out.push_str("\\r"),
            9 => out.push_str("\\t"),
            c if c < 0x20 => out.push_str(&format!("\\u{:04x}", c)),
            c => out.push(c as char),
        }
    }
    out.push('"');
}
