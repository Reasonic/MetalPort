// One fixed-shape dense decoder layer. The reference backend supplies weight
// storage and Metal pipelines. Replay owns the commands and uses Metal directly.
use std::{env, ffi::c_void, fs, path::Path, ptr, slice, time::Instant};
type Handle = *mut c_void;
type Size = usize;

extern "C" {
    fn invalidate(s: Handle);
    fn kv_pipeline(s: Handle, src: *const i8) -> Handle;
    fn tensor_buffer(t: Handle, offset: *mut usize) -> Handle;
    fn open_session() -> Handle;
    fn graph_context(s: Handle) -> Handle;
    fn close_session(s: Handle);
    fn allocate_graph(s: Handle, out: Handle);
    fn compile_graph(s: Handle, plan: Handle);
    fn control(s: Handle);
    fn begin_metal(s: Handle) -> Handle;
    fn finish_metal(s: Handle);
    fn pool_start() -> Handle;
    fn pool_end(p: Handle);
    fn pipeline(e: Handle, p: Handle);
    fn buffer(e: Handle, b: Handle, i: Size, o: Size);
    fn offset_only(e: Handle, i: Size, o: Size);
    fn constant_data(e: Handle, b: *const u8, i: Size, n: Size);
    fn scratch(e: Handle, i: Size, n: Size);
    fn dispatch_groups(e: Handle, g: *const usize);
    fn barrier(e: Handle);
    fn ggml_new_tensor_2d(c: Handle, t: i32, x: i64, y: i64) -> Handle;
    fn ggml_nbytes(t: Handle) -> Size;
    fn ggml_backend_tensor_set(t: Handle, p: *const u8, off: Size, n: Size);
    fn ggml_backend_tensor_get(t: Handle, p: *mut u8, off: Size, n: Size);
    fn ggml_mul_mat(c: Handle, w: Handle, x: Handle) -> Handle;
    fn ggml_mul(c: Handle, x: Handle, y: Handle) -> Handle;
    fn ggml_add(c: Handle, x: Handle, y: Handle) -> Handle;
    fn ggml_rms_norm(c: Handle, x: Handle, eps: f32) -> Handle;
    fn ggml_reshape_3d(c: Handle, x: Handle, a: i64, b: i64, d: i64) -> Handle;
    fn ggml_reshape_2d(c: Handle, x: Handle, a: i64, b: i64) -> Handle;
    fn ggml_permute(c: Handle, x: Handle, a: i32, b: i32, d: i32, e: i32) -> Handle;
    fn ggml_rope_ext(
        c: Handle,
        x: Handle,
        pos: Handle,
        freq: Handle,
        hd: i32,
        mode: i32,
        ctx: i32,
        base: f32,
        scale: f32,
        ext: f32,
        attn: f32,
        fast: f32,
        slow: f32,
    ) -> Handle;
    fn ggml_cast(c: Handle, x: Handle, dtype: i32) -> Handle;
    fn ggml_flash_attn_ext(
        c: Handle,
        q: Handle,
        k: Handle,
        v: Handle,
        mask: Handle,
        scale: f32,
        bias: f32,
        cap: f32,
    ) -> Handle;
    fn ggml_swiglu_split(c: Handle, gate: Handle, up: Handle) -> Handle;
}

#[derive(Clone, PartialEq, Debug)]
enum Command {
    Cast(Handle),
    Kernel(Handle),
    Buffer(usize, Handle, usize),
    Offset(usize, usize),
    Bytes(usize, Vec<u8>),
    Scratch(usize, usize),
    Grid([usize; 6]),
    Barrier,
    End,
}

#[no_mangle]
unsafe extern "C" fn record_event(
    plan: Handle,
    op: u32,
    obj: Handle,
    a: usize,
    b: usize,
    c: usize,
    d: usize,
    e: usize,
    f: usize,
) {
    let commands = &mut *plan.cast::<Vec<Command>>();
    commands.push(match op {
        0 => Command::Kernel(obj),
        1 => Command::Buffer(a, obj, b),
        2 => Command::Bytes(a, slice::from_raw_parts(obj.cast(), b).to_vec()),
        3 => Command::Scratch(a, b),
        4 => Command::Grid([a, b, c, d, e, f]),
        5 => Command::Barrier,
        6 => Command::End,
        7 => Command::Cast(obj),
        _ => panic!("Unknown Metal command"),
    });
}

// Metal bindings persist across compute pipelines within one encoder. Keep
// buffer and byte arguments in the same namespace. Never remove a barrier.
fn optimize(commands: &[Command]) -> Vec<Command> {
    use Command::*;
    assert_eq!(commands.last(), Some(&End));
    let mut out = Vec::new();
    let mut slots: [Option<&Command>; 31] = [None; 31];
    let mut active = None;
    for (index, cmd) in commands.iter().enumerate() {
        match *cmd {
            Kernel(p) => {
                if active == Some(p) {
                    continue;
                }
                active = Some(p);
            }
            Buffer(i, p, o) => {
                let old = slots[i].replace(cmd);
                if old == Some(cmd) {
                    continue;
                }
                if !p.is_null() && matches!(old,Some(Buffer(_,b,_)) if *b==p) {
                    out.push(Offset(i, o));
                    continue;
                }
            }
            Bytes(i, _) => {
                if slots[i].replace(cmd) == Some(cmd) {
                    continue;
                }
            }
            Grid(g) => assert!(active.is_some() && g.iter().all(|v| *v > 0)),
            End => assert_eq!(index + 1, commands.len()),
            Offset(..) => panic!("Plan was already optimized"),
            _ => {}
        }
        out.push(cmd.clone());
    }
    out
}

// The layer builder makes two unaliased K/V tensors. Delay the first cast
// until both sources exist. The only consumer of either cast is attention.
// Fail closed if GGML changes the one-dispatch cast contract.
fn combine_casts(ops: &[Command], targets: [Handle; 2], pack: &[Command]) -> Vec<Command> {
    use Command::*;
    let mut out = Vec::new();
    let mut inside = false;
    let mut done = 0;
    for op in ops {
        match op {
            Cast(t) => {
                assert!(!inside && done < 2 && *t == targets[done]);
                inside = true;
            }
            Grid(_) if inside => {
                done += 1;
                inside = false;
                if done == 2 {
                    out.extend_from_slice(pack);
                }
            }
            Barrier => out.push(Barrier),
            End if inside => panic!("Missing cast"),
            _ if inside => {}
            _ => out.push(op.clone()),
        }
    }
    assert_eq!(done, 2);
    out
}
unsafe fn pack_plan(s: Handle, tensors: [Handle; 4], elements: usize) -> Vec<Command> {
    use Command::*;
    let src = concat!(include_str!("pack.metal"), "\0");
    let kernel = kv_pipeline(s, src.as_ptr().cast());
    assert_eq!(elements % 4, 0);
    let mut ops = vec![Barrier, Kernel(kernel)];
    for (i, &t) in tensors.iter().enumerate() {
        assert_eq!(ggml_nbytes(t), elements * if i < 2 { 4 } else { 2 });
        let mut offset = 0;
        let b = tensor_buffer(t, &mut offset);
        ops.push(Buffer(i, b, offset));
    }
    let vectors = u32::try_from(elements / 4).unwrap();
    ops.push(Bytes(4, vectors.to_ne_bytes().to_vec()));
    ops.push(Grid([(vectors as usize).div_ceil(128), 1, 1, 128, 1, 1]));
    ops.push(Barrier);
    ops
}

struct Session(Handle);
impl Drop for Session {
    fn drop(&mut self) {
        unsafe { close_session(self.0) }
    }
}

struct Layer {
    // Commands borrow the underlying session's buffers and pipelines.
    session: Session,
    x: Handle,
    y: Handle,
    plain: Vec<Command>,
    compact: Vec<Command>,
    fused: Vec<Command>,
    inputs: [Vec<u8>; 2],
    d: usize,
}
unsafe fn upload(t: Handle, bytes: &[u8]) {
    assert_eq!(ggml_nbytes(t), bytes.len());
    ggml_backend_tensor_set(t, bytes.as_ptr(), 0, bytes.len())
}
// Only use initialized, padding-free primitive types.
trait Plain: Copy {}
impl Plain for u16 {}
impl Plain for f32 {}
impl Plain for i32 {}
fn as_bytes<T: Plain>(data: &[T]) -> &[u8] {
    unsafe { slice::from_raw_parts(data.as_ptr().cast(), std::mem::size_of_val(data)) }
}

unsafe fn capture(
    root: &Path,
    session: &Session,
    x: Handle,
    max: usize,
    d: usize,
    n: usize,
) -> ([Vec<u8>; 2], Vec<Command>) {
    let data = fs::read(root.join("input")).unwrap();
    assert_eq!(data.len(), 2 * max * d * 4);
    let inputs = std::array::from_fn(|i| data[i * max * d * 4..(i * max + n) * d * 4].to_owned());
    upload(x, &inputs[0]);
    control(session.0);
    let mut plain = Vec::<Command>::new();
    compile_graph(session.0, ptr::from_mut(&mut plain).cast());

    (inputs, plain)
}

impl Layer {
    unsafe fn projection(root: &Path, n: usize, config: &str) -> Self {
        let fields: Vec<_> = config
            .split_whitespace()
            .map(|v| v.parse::<usize>().unwrap())
            .collect();
        let [width, d, ty, max]: [usize; 4] = fields.try_into().unwrap();
        assert!((1..=8192).contains(&width) && (1..=32768).contains(&d));
        assert!(n > 0 && n <= max && max <= 4096);
        assert!(match ty {
            8 => width % 32 == 0,
            13 | 14 => width % 256 == 0,
            _ => false,
        });
        let session = Session(open_session());
        let c = graph_context(session.0);
        let x = ggml_new_tensor_2d(c, 0, width as i64, n as i64);
        let w = ggml_new_tensor_2d(c, ty as i32, width as i64, d as i64);
        let y = ggml_mul_mat(c, w, x);
        allocate_graph(session.0, y);
        upload(w, &fs::read(root.join("weight")).unwrap());
        let (inputs, plain) = capture(root, &session, x, max, width, n);
        assert!(plain.iter().any(|cmd| matches!(cmd, Command::Grid(_))));
        let compact = optimize(&plain);
        Self {
            session,
            x,
            y,
            plain,
            compact,
            inputs,
            d,
            fused: vec![],
        }
    }

    unsafe fn load(root: &Path, n: usize) -> Self {
        let cfg = fs::read_to_string(root.join("config")).unwrap();
        if let Some(rest) = cfg.strip_prefix("projection ") {
            return Self::projection(root, n, rest);
        }
        let mut fields = cfg.split_whitespace();
        let mut size = || fields.next().unwrap().parse::<usize>().unwrap();
        let (d, qh, kh, hidden) = (size(), size(), size(), size());
        assert!((1..=8192).contains(&d) && (1..=32768).contains(&hidden));
        assert!(kh > 0 && qh >= kh && qh % kh == 0 && d % qh == 0);
        let hd = d / qh;
        assert!(matches!(hd, 64 | 128));
        let eps = fields.next().unwrap().parse::<f32>().unwrap();
        let base = fields.next().unwrap().parse::<f32>().unwrap();
        assert!(eps > 0. && eps.is_finite() && base > 1. && base.is_finite());
        let biased = match fields.next() {
            Some("1") => true,
            Some("0") => false,
            _ => panic!("bad bias"),
        };
        let max = fields.next().unwrap().parse::<usize>().unwrap();
        assert!(n > 0 && n <= max && max <= 4096);
        let session = Session(open_session());
        let c = graph_context(session.0);
        let tensor = |ty, a: usize, b: usize| ggml_new_tensor_2d(c, ty, a as i64, b as i64);
        let mut weights = Vec::new();
        let mut weight = |name: &str, a: usize, b: usize| {
            let ty = fields.next().unwrap().parse::<i32>().unwrap();
            assert!(if b == 1 {
                ty == 0
            } else {
                match ty {
                    8 => a % 32 == 0,
                    13 | 14 => a % 256 == 0,
                    _ => false,
                }
            });
            let t = tensor(ty, a, b);
            weights.push((t, root.join(name)));
            t
        };
        let norm = weight("attn_norm.weight", d, 1);
        let qw = weight("attn_q.weight", d, d);
        let kw = weight("attn_k.weight", d, kh * hd);
        let vw = weight("attn_v.weight", d, kh * hd);
        let ow = weight("attn_output.weight", d, d);
        let fnorm = weight("ffn_norm.weight", d, 1);
        let gate = weight("ffn_gate.weight", d, hidden);
        let up = weight("ffn_up.weight", d, hidden);
        let down = weight("ffn_down.weight", hidden, d);
        let x = tensor(0, d, n);
        let pos = tensor(26, n, 1);
        let mask = tensor(1, n, n);
        let z = ggml_mul(c, ggml_rms_norm(c, x, eps), norm);
        let mut project = |w, heads: usize, name: &str, rotate: bool| {
            let mut v = ggml_mul_mat(c, w, z);
            if biased {
                v = ggml_add(c, v, weight(name, hd * heads, 1))
            }
            v = ggml_reshape_3d(c, v, hd as i64, heads as i64, n as i64);
            if rotate {
                v = ggml_rope_ext(
                    c,
                    v,
                    pos,
                    ptr::null_mut(),
                    hd as i32,
                    if biased { 2 } else { 0 },
                    max as i32,
                    base,
                    1.,
                    0.,
                    1.,
                    0.,
                    0.,
                )
            }
            v
        };
        let q = project(qw, qh, "attn_q.bias", true);
        let k = project(kw, kh, "attn_k.bias", true);
        let v = project(vw, kh, "attn_v.bias", false);
        assert!(fields.next().is_none());
        let perm = |v| ggml_permute(c, v, 0, 2, 1, 3);
        let keys = ggml_cast(c, k, 1);
        let values = ggml_cast(c, v, 1);
        let a = ggml_flash_attn_ext(
            c,
            perm(q),
            perm(keys),
            perm(values),
            mask,
            1. / (hd as f32).sqrt(),
            0.,
            0.,
        );
        let r = ggml_add(
            c,
            ggml_mul_mat(c, ow, ggml_reshape_2d(c, a, d as i64, n as i64)),
            x,
        );
        let f = ggml_mul(c, ggml_rms_norm(c, r, eps), fnorm);
        let mid = ggml_swiglu_split(c, ggml_mul_mat(c, gate, f), ggml_mul_mat(c, up, f));
        let y = ggml_add(c, ggml_mul_mat(c, down, mid), r);
        allocate_graph(session.0, y);
        for (t, file) in weights {
            upload(t, &fs::read(file).unwrap())
        }
        let positions: Vec<i32> = (0..n as i32).collect();
        let mut triangle = vec![0u16; n * n];
        for i in 0..n {
            triangle[i * n + i + 1..(i + 1) * n].fill(0xfc00)
        }
        upload(pos, as_bytes(&positions));
        upload(mask, as_bytes(&triangle));
        let (inputs, mut plain) = capture(root, &session, x, max, d, n);
        let pack = pack_plan(session.0, [k, v, keys, values], kh * hd * n);
        let fused = optimize(&combine_casts(&plain, [keys, values], &pack));
        plain.retain(|op| !matches!(op, Command::Cast(_)));
        let compact = optimize(&plain);
        assert!(
            plain
                .iter()
                .filter(|v| matches!(v, Command::Grid(_)))
                .count()
                >= 7
        );
        Self {
            session,
            x,
            y,
            plain,
            compact,
            inputs,
            d,
            fused,
        }
    }

    unsafe fn run(&self, variant: usize) {
        let s = self.session.0;
        if variant == 0 {
            control(s);
            return;
        }
        let commands = if variant == 1 {
            &self.plain
        } else if variant == 2 {
            &self.compact
        } else {
            &self.fused
        };
        let e = begin_metal(s);
        for op in commands {
            match op {
                Command::Cast(_) => unreachable!(),
                Command::Kernel(p) => pipeline(e, *p),
                Command::Buffer(i, b, o) => buffer(e, *b, *i, *o),
                Command::Offset(i, o) => offset_only(e, *i, *o),
                Command::Bytes(i, bytes) => constant_data(e, bytes.as_ptr(), *i, bytes.len()),
                Command::Scratch(i, n) => scratch(e, *i, *n),
                Command::Grid(g) => dispatch_groups(e, g.as_ptr()),
                Command::Barrier => barrier(e),
                Command::End => finish_metal(s),
            }
        }
    }
}
const NAMES: [&str; 4] = ["ggml", "rust", "rust_compact", "rust_kv"];
// Balanced Williams square. Each backend appears once in each slot and
// follows each of the other backends once per cycle.
const ORDER: [[usize; 4]; 4] = [[0, 1, 3, 2], [1, 2, 0, 3], [2, 3, 1, 0], [3, 0, 2, 1]];

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let dot = |x: &[f32], y: &[f32]| {
        x.iter()
            .zip(y)
            .map(|(p, q)| *p as f64 * *q as f64)
            .sum::<f64>()
    };
    dot(a, b) / (dot(a, a) * dot(b, b)).sqrt()
}
fn main() {
    let args: Vec<_> = env::args().collect();
    let root = Path::new(&args[1]);
    let n = args[2].parse::<usize>().unwrap();
    let requested = args[3].parse::<usize>().unwrap();
    assert!((1..=600).contains(&requested));
    // Always complete a counterbalanced cycle for both inputs.
    let rounds = requested.next_multiple_of(8);
    let layer = unsafe { Layer::load(root, n) };
    let Session(session) = layer.session;
    let poison = vec![0xff; n * layer.d * 4];
    let mut got = vec![0f32; n * layer.d];
    let mut gold = Vec::new();
    let mut clock = Vec::new();
    for i in 0..2 {
        unsafe {
            upload(layer.x, &layer.inputs[i]);
            control(session);
            ggml_backend_tensor_get(layer.y, got.as_mut_ptr().cast(), 0, poison.len());
        }
        assert!(got.iter().all(|x| x.is_finite()));
        gold.push(got.clone());
    }
    assert_ne!(gold[0], gold[1]);
    if n == 4 {
        let raw = fs::read(root.join("reference")).unwrap();
        let reference: Vec<_> = raw
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        assert_eq!(reference.len(), n * layer.d * 2);
        for (i, values) in reference.chunks_exact(n * layer.d).enumerate() {
            let similarity = cosine(values, &gold[i]);
            eprintln!("fp64_cosine_{i} {similarity:.10}");
            assert!(similarity > 0.9999, "Layer disagrees with independent FP64");
        }
    }
    let count = layer
        .plain
        .iter()
        .filter(|op| matches!(op, Command::Grid(_)))
        .count();
    let offsets = layer
        .compact
        .iter()
        .filter(|op| matches!(op, Command::Offset(..)))
        .count();
    eprintln!(
        "dispatches {count} raw {} compact {} offsets {offsets}",
        layer.plain.len(),
        layer.compact.len()
    );
    for round in 0..rounds + 8 {
        let i = (round + round / 4) % 2;
        let pair = [[0, 1], [1, 0]][(round + round / 2) % 2];
        let order: &[usize] = if layer.fused.is_empty() {
            &pair
        } else {
            &ORDER[round % 4]
        };
        for &variant in order {
            unsafe {
                let pool = pool_start();
                upload(layer.x, &layer.inputs[i]);
                if round < 8 {
                    invalidate(session);
                }
                upload(layer.y, &poison);
                let now = Instant::now();
                layer.run(variant);
                let ns = now.elapsed().as_nanos();
                ggml_backend_tensor_get(layer.y, got.as_mut_ptr().cast(), 0, poison.len());
                pool_end(pool);
                assert!(
                    as_bytes(&got) == as_bytes(&gold[i]),
                    "Output mismatch {} round {round}",
                    NAMES[variant]
                );
                if round >= 8 {
                    clock.push((round - 8, i, variant, ns))
                }
            }
        }
    }
    println!("round,input,backend,ns");
    for (round, i, variant, ns) in clock {
        println!("{round},{i},{},{ns}", NAMES[variant])
    }
    eprintln!("PASS {n} positions, {rounds} matched rounds, all output bytes identical");
}

#[cfg(test)]
mod tests {
    use super::*;
    use Command::*;
    #[test]
    fn bindings_are_typed() {
        let p = ptr::dangling_mut::<u8>().cast();
        let input = [
            Kernel(p),
            Buffer(0, p, 0),
            Grid([1; 6]),
            Barrier,
            Kernel(p),
            Buffer(0, p, 8),
            Buffer(0, p, 8),
            Bytes(0, vec![1]),
            Bytes(0, vec![1]),
            Buffer(0, p, 16),
            Grid([2; 6]),
            End,
        ];
        assert_eq!(
            optimize(&input),
            vec![
                Kernel(p),
                Buffer(0, p, 0),
                Grid([1; 6]),
                Barrier,
                Offset(0, 8),
                Bytes(0, vec![1]),
                Buffer(0, p, 16),
                Grid([2; 6]),
                End
            ]
        );
    }
    #[test]
    #[should_panic]
    fn incomplete() {
        optimize(&[Barrier]);
    }
    #[test]
    #[should_panic]
    fn missing_pipeline() {
        optimize(&[Grid([2; 6]), End]);
    }
    #[test]
    fn fusion_preserves_producers_and_barriers() {
        let k = ptr::dangling_mut::<u8>().cast();
        let v = ptr::dangling_mut::<u32>().cast();
        let cast = Grid([1; 6]);
        let producer = Grid([2; 6]);
        let pack = Grid([3; 6]);
        let ops = [
            Cast(k),
            Barrier,
            cast.clone(),
            producer.clone(),
            Cast(v),
            cast,
            End,
        ];
        assert_eq!(
            combine_casts(&ops, [k, v], &[pack.clone()]),
            [Barrier, producer, pack, End]
        );
    }
    #[test]
    #[should_panic]
    fn incomplete_cast_pair() {
        let k = ptr::dangling_mut::<u8>().cast();
        combine_casts(&[Cast(k), Grid([1; 6]), End], [k, k], &[]);
    }
    #[test]
    fn balanced() {
        for v in 0..4 {
            for slot in 0..4 {
                assert_eq!(ORDER.iter().filter(|r| r[slot] == v).count(), 1);
            }
        }
    }
}
