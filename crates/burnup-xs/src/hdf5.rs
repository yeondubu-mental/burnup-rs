//! Minimal pure-Rust HDF5 reader for OpenMC ENDF/B-VIII.0 neutron libraries.
//!
//! Supported subset: superblock v0/v1, object headers v1 (and v2 with compact links),
//! symbol-table groups of any B-tree depth, and unfiltered compact or contiguous datasets of
//! numbers. Chunked, compressed, external and variable-length data are rejected with
//! [`Hdf5Error::Unsupported`] instead of being misread.
//!
//! File contents are read on demand, so opening a 100 MB library costs a few small reads.

use std::collections::HashSet;
use std::fmt;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::{Arc, Mutex};

const SIGNATURE: [u8; 8] = *b"\x89HDF\r\n\x1a\n";
const UNDEFINED: u64 = u64::MAX;

const MSG_DATASPACE: u16 = 0x0001;
const MSG_DATATYPE: u16 = 0x0003;
const MSG_LINK: u16 = 0x0006;
const MSG_EXTERNAL_FILES: u16 = 0x0007;
const MSG_LAYOUT: u16 = 0x0008;
const MSG_FILTERS: u16 = 0x000B;
const MSG_ATTRIBUTE: u16 = 0x000C;
const MSG_CONTINUATION: u16 = 0x0010;
const MSG_SYMBOL_TABLE: u16 = 0x0011;

/// Failure while reading an HDF5 file.
#[derive(Debug, Clone)]
pub enum Hdf5Error {
    /// The operating system reported an I/O failure.
    Io(String),
    /// The file is not valid HDF5, or a value does not have the requested type or shape.
    Format(String),
    /// The requested object or attribute does not exist.
    NotFound(String),
    /// Valid HDF5 that uses a feature outside the supported subset.
    Unsupported(String),
}

impl fmt::Display for Hdf5Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(m) => write!(f, "HDF5 I/O error: {m}"),
            Self::Format(m) => write!(f, "HDF5 format error: {m}"),
            Self::NotFound(m) => write!(f, "HDF5 object not found: {m}"),
            Self::Unsupported(m) => write!(f, "unsupported HDF5 feature: {m}"),
        }
    }
}

impl std::error::Error for Hdf5Error {}

impl From<std::io::Error> for Hdf5Error {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e.to_string())
    }
}

type Result<T> = std::result::Result<T, Hdf5Error>;

fn format_err<T>(msg: impl Into<String>) -> Result<T> {
    Err(Hdf5Error::Format(msg.into()))
}

fn unsupported<T>(msg: impl Into<String>) -> Result<T> {
    Err(Hdf5Error::Unsupported(msg.into()))
}

/// Bounds-checked little-endian cursor.
struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        let rest = &self.buf[self.pos..];
        if n > rest.len() {
            return format_err("truncated structure");
        }
        self.pos += n;
        Ok(&rest[..n])
    }

    fn skip(&mut self, n: usize) -> Result<()> {
        self.bytes(n).map(|_| ())
    }

    fn uint(&mut self, n: usize) -> Result<u64> {
        debug_assert!(n <= 8);
        Ok(le_uint(self.bytes(n)?))
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.bytes(1)?[0])
    }

    fn u16(&mut self) -> Result<u16> {
        Ok(self.uint(2)? as u16)
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(self.uint(4)? as u32)
    }

    fn u64(&mut self) -> Result<u64> {
        self.uint(8)
    }

    fn remaining(&self) -> usize {
        self.buf.len() - self.pos
    }
}

fn le_uint(bytes: &[u8]) -> u64 {
    bytes.iter().rev().fold(0, |v, &b| (v << 8) | u64::from(b))
}

/// Bytes up to the first NUL, as text.
fn c_string(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

fn pad8(n: usize) -> usize {
    n.div_ceil(8) * 8
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TypeClass {
    Integer { signed: bool },
    Float,
    FixedString,
}

#[derive(Debug, Clone, Copy)]
struct Datatype {
    class: TypeClass,
    size: usize,
}

impl Datatype {
    fn parse(buf: &[u8]) -> Result<Self> {
        let mut c = Cursor::new(buf);
        let class = c.u8()? & 0x0F;
        let flags = c.uint(3)?;
        let size = c.u32()? as usize;
        let numeric = matches!(class, 0 | 1);
        // Bit 0 is the byte order; for floats bit 6 additionally marks VAX order.
        if numeric && (flags & 1 != 0 || (class == 1 && flags & 0x40 != 0)) {
            return unsupported("non-little-endian number");
        }
        let class = match (class, size) {
            (0, 1 | 2 | 4 | 8) => TypeClass::Integer {
                signed: flags & 0x08 != 0,
            },
            (1, 4 | 8) => TypeClass::Float,
            (3, _) => TypeClass::FixedString,
            _ => return unsupported(format!("datatype class {class} with size {size}")),
        };
        Ok(Self { class, size })
    }

    /// Decodes one number; `raw` must be exactly `self.size` bytes.
    fn to_f64(self, raw: &[u8]) -> Result<f64> {
        let bits = le_uint(raw);
        match self.class {
            TypeClass::Float if self.size == 8 => Ok(f64::from_bits(bits)),
            TypeClass::Float => Ok(f64::from(f32::from_bits(bits as u32))),
            TypeClass::Integer { signed: true } => Ok(self.sign_extend(bits) as f64),
            TypeClass::Integer { signed: false } => Ok(bits as f64),
            TypeClass::FixedString => format_err("expected a number, found a string"),
        }
    }

    fn to_i64(self, raw: &[u8]) -> Result<i64> {
        let bits = le_uint(raw);
        match self.class {
            TypeClass::Integer { signed: true } => Ok(self.sign_extend(bits)),
            TypeClass::Integer { signed: false } => i64::try_from(bits)
                .map_err(|_| Hdf5Error::Format("integer does not fit in i64".into())),
            _ => format_err("expected an integer"),
        }
    }

    fn sign_extend(self, bits: u64) -> i64 {
        let shift = 64 - 8 * self.size as u32;
        ((bits << shift) as i64) >> shift
    }
}

/// Dimensions of a dataspace; empty for a scalar.
fn parse_dataspace(buf: &[u8]) -> Result<Vec<u64>> {
    let mut c = Cursor::new(buf);
    let version = c.u8()?;
    let rank = c.u8()? as usize;
    c.skip(1)?;
    match version {
        1 => c.skip(5)?,
        2 => {
            if c.u8()? == 2 {
                return Ok(vec![0]); // null dataspace
            }
        }
        v => return unsupported(format!("dataspace version {v}")),
    }
    (0..rank).map(|_| c.u64()).collect()
}

fn element_count(dims: &[u64]) -> Result<u64> {
    dims.iter()
        .try_fold(1u64, |n, &d| n.checked_mul(d))
        .ok_or_else(|| Hdf5Error::Format("dataspace size overflows".into()))
}

#[derive(Debug)]
struct Attribute {
    name: String,
    datatype: Vec<u8>,
    dims: Vec<u64>,
    data: Vec<u8>,
}

impl Attribute {
    fn parse(buf: &[u8]) -> Result<Self> {
        let mut c = Cursor::new(buf);
        let version = c.u8()?;
        if !(1..=3).contains(&version) {
            return unsupported(format!("attribute version {version}"));
        }
        let flags = c.u8()?;
        if version >= 2 && flags & 0x03 != 0 {
            return unsupported("attribute with shared datatype or dataspace");
        }
        let name_size = c.u16()? as usize;
        let type_size = c.u16()? as usize;
        let space_size = c.u16()? as usize;
        if version == 3 {
            c.skip(1)?; // name character set
        }
        // Only version 1 pads the three variable-size fields.
        let stored = |n: usize| if version == 1 { pad8(n) } else { n };
        let name = c_string(c.bytes(stored(name_size))?);
        let datatype = c.bytes(stored(type_size))?.to_vec();
        let dims = parse_dataspace(c.bytes(stored(space_size))?)?;
        Ok(Self {
            name,
            datatype,
            dims,
            data: c.bytes(c.remaining())?.to_vec(),
        })
    }

    /// Datatype and bytes of a single-element attribute.
    fn single(&self) -> Result<(Datatype, &[u8])> {
        let datatype = Datatype::parse(&self.datatype)?;
        if element_count(&self.dims)? != 1 {
            return format_err(format!(
                "attribute '{}' has shape {:?}, expected one value",
                self.name, self.dims
            ));
        }
        match self.data.get(..datatype.size) {
            Some(raw) => Ok((datatype, raw)),
            None => format_err(format!("attribute '{}' is truncated", self.name)),
        }
    }
}

enum Storage {
    Compact(Vec<u8>),
    Contiguous(u64),
}

fn parse_layout(buf: &[u8]) -> Result<Storage> {
    let mut c = Cursor::new(buf);
    let version = c.u8()?;
    let class = match version {
        1 | 2 => {
            let rank = c.u8()? as usize;
            let class = c.u8()?;
            c.skip(5)?;
            if class == 1 {
                return Ok(Storage::Contiguous(c.u64()?));
            }
            if class == 0 {
                c.skip(4 * rank)?;
                let size = c.u32()? as usize;
                return Ok(Storage::Compact(c.bytes(size)?.to_vec()));
            }
            class
        }
        3 | 4 => match c.u8()? {
            0 => {
                let size = c.u16()? as usize;
                return Ok(Storage::Compact(c.bytes(size)?.to_vec()));
            }
            1 => return Ok(Storage::Contiguous(c.u64()?)),
            class => class,
        },
        v => return unsupported(format!("data layout version {v}")),
    };
    unsupported(format!("data layout class {class} (chunked or virtual)"))
}

struct Message {
    kind: u16,
    shared: bool,
    body: Vec<u8>,
}

/// Read-only handle to an HDF5 file.
#[derive(Debug)]
pub struct Hdf5File {
    file: Mutex<File>,
    len: u64,
    root: u64,
}

impl Hdf5File {
    /// Opens a file and validates its superblock.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref();
        let io = |e: std::io::Error| Hdf5Error::Io(format!("{}: {e}", path.display()));
        let file = File::open(path).map_err(io)?;
        let len = file.metadata().map_err(io)?.len();
        let mut this = Self {
            file: Mutex::new(file),
            len,
            root: 0,
        };
        if len < 16 {
            return format_err(format!("{}: too short for HDF5", path.display()));
        }
        let head = this.read_at(0, 16)?;
        if head[..8] != SIGNATURE {
            return format_err(format!("{}: missing HDF5 signature", path.display()));
        }
        // Version 1 adds four bytes (indexed-storage K and padding) before the addresses.
        let addresses = match head[8] {
            0 => 24,
            1 => 28,
            v => return unsupported(format!("superblock version {v}")),
        };
        if head[13] != 8 || head[14] != 8 {
            return unsupported("offset or length size other than 8 bytes");
        }
        let body = this.read_at(addresses, 48)?;
        let mut c = Cursor::new(&body);
        if c.u64()? != 0 {
            return unsupported("non-zero base address");
        }
        c.skip(24)?; // free space, end of file, driver information
        c.skip(8)?; // root link name offset
        this.root = c.u64()?;
        Ok(this)
    }

    /// Names of the links in a group.
    pub fn list_group(&self, path: &str) -> Result<Vec<String>> {
        let links = self.links(self.resolve(path)?, path)?;
        Ok(links.into_iter().map(|(name, _)| name).collect())
    }

    /// Whether `path` resolves to an object.
    pub fn exists(&self, path: &str) -> bool {
        self.resolve(path).is_ok()
    }

    /// Reads a scalar or one-dimensional numeric dataset as `f64`.
    pub fn read_f64_vec(&self, path: &str) -> Result<Vec<f64>> {
        let messages = self.messages(self.resolve(path)?)?;
        for (kind, what) in [
            (MSG_FILTERS, "filtered (compressed) dataset"),
            (MSG_EXTERNAL_FILES, "externally stored dataset"),
        ] {
            if messages.iter().any(|m| m.kind == kind) {
                return unsupported(format!("{path}: {what}"));
            }
        }
        let body = |kind: u16, what: &str| match messages.iter().find(|m| m.kind == kind) {
            Some(m) if m.shared => unsupported(format!("{path}: shared {what}")),
            Some(m) => Ok(m.body.as_slice()),
            None => format_err(format!("{path} is not a dataset: no {what}")),
        };
        let dims = parse_dataspace(body(MSG_DATASPACE, "dataspace")?)?;
        if dims.len() > 1 {
            return unsupported(format!("{path}: dataset of rank {}", dims.len()));
        }
        let datatype = Datatype::parse(body(MSG_DATATYPE, "datatype")?)?;
        if datatype.class == TypeClass::FixedString {
            return format_err(format!("{path}: expected numbers, found strings"));
        }
        let layout = parse_layout(body(MSG_LAYOUT, "data layout")?)?;
        let size = element_count(&dims)?
            .checked_mul(datatype.size as u64)
            .ok_or_else(|| Hdf5Error::Format(format!("{path}: size overflows")))?;
        if size == 0 {
            return Ok(Vec::new());
        }
        let raw = match layout {
            Storage::Compact(raw) => raw,
            Storage::Contiguous(UNDEFINED) => {
                return unsupported(format!("{path}: dataset was never written"))
            }
            Storage::Contiguous(address) => self.read_at(address, size)?,
        };
        if (raw.len() as u64) < size {
            return format_err(format!("{path}: stored data is truncated"));
        }
        raw[..size as usize]
            .chunks_exact(datatype.size)
            .map(|v| datatype.to_f64(v))
            .collect()
    }

    /// Reads a dataset holding exactly one number.
    pub fn read_f64_scalar(&self, path: &str) -> Result<f64> {
        match self.read_f64_vec(path)?[..] {
            [v] => Ok(v),
            ref v => format_err(format!("{path}: {} values, expected one", v.len())),
        }
    }

    /// Reads a single-valued integer attribute.
    pub fn read_attr_i64(&self, path: &str, attr_name: &str) -> Result<i64> {
        let attr = self.attribute(path, attr_name)?;
        let (datatype, raw) = attr.single()?;
        datatype.to_i64(raw)
    }

    /// Reads a single-valued numeric attribute; integers are converted.
    pub fn read_attr_f64(&self, path: &str, attr_name: &str) -> Result<f64> {
        let attr = self.attribute(path, attr_name)?;
        let (datatype, raw) = attr.single()?;
        datatype.to_f64(raw)
    }

    /// Reads a single-valued fixed-length string attribute.
    pub fn read_attr_string(&self, path: &str, attr_name: &str) -> Result<String> {
        let attr = self.attribute(path, attr_name)?;
        let (datatype, raw) = attr.single()?;
        if datatype.class != TypeClass::FixedString {
            return format_err(format!("attribute '{attr_name}' of {path} is not a string"));
        }
        Ok(c_string(raw).trim_end().to_string())
    }

    fn attribute(&self, path: &str, name: &str) -> Result<Attribute> {
        for m in self.messages(self.resolve(path)?)? {
            if m.kind != MSG_ATTRIBUTE {
                continue;
            }
            if m.shared {
                return unsupported(format!("{path}: shared attribute"));
            }
            let attr = Attribute::parse(&m.body)?;
            if attr.name == name {
                return Ok(attr);
            }
        }
        Err(Hdf5Error::NotFound(format!("attribute '{name}' of {path}")))
    }

    fn read_at(&self, offset: u64, size: u64) -> Result<Vec<u8>> {
        // Checked before allocating, so a corrupt size cannot request absurd memory.
        let end = offset.checked_add(size);
        if !end.is_some_and(|end| end <= self.len) {
            return format_err(format!("{size} bytes at {offset} exceed the file"));
        }
        let mut buf = vec![0; size as usize];
        let mut file = self.file.lock().unwrap_or_else(|e| e.into_inner());
        file.seek(SeekFrom::Start(offset))?;
        file.read_exact(&mut buf)?;
        Ok(buf)
    }

    /// Object header address of an absolute path.
    fn resolve(&self, path: &str) -> Result<u64> {
        let mut address = self.root;
        for part in path.split('/').filter(|p| !p.is_empty()) {
            address = self
                .links(address, path)?
                .into_iter()
                .find(|(name, _)| name == part)
                .ok_or_else(|| Hdf5Error::NotFound(path.to_string()))?
                .1;
            if address == UNDEFINED {
                return unsupported(format!("{path}: soft or external link '{part}'"));
            }
        }
        Ok(address)
    }

    /// All messages of an object header, following continuation blocks.
    fn messages(&self, address: u64) -> Result<Vec<Message>> {
        let head = self.read_at(address, 16)?;
        // (offset, size) of the message blocks still to be parsed.
        let mut blocks = Vec::new();
        let mut v2_flags = None;
        if head[..4] == *b"OHDR" {
            if head[4] != 2 {
                return unsupported(format!("object header version {}", head[4]));
            }
            let flags = head[5];
            let width = 1u64 << (flags & 0x03);
            let mut offset = address + 6;
            offset += if flags & 0x20 != 0 { 16 } else { 0 }; // time stamps
            offset += if flags & 0x10 != 0 { 4 } else { 0 }; // attribute phase change
            let size = le_uint(&self.read_at(offset, width)?);
            blocks.push((offset + width, size));
            v2_flags = Some(flags);
        } else if head[0] == 1 {
            blocks.push((address + 16, le_uint(&head[8..12])));
        } else {
            return format_err(format!("no object header at {address}"));
        }

        let mut messages = Vec::new();
        let mut visited = HashSet::new();
        while let Some((offset, size)) = blocks.pop() {
            if !visited.insert(offset) {
                return format_err("cyclic object header continuation");
            }
            let block = self.read_at(offset, size)?;
            let mut c = Cursor::new(&block);
            let prefix = match v2_flags {
                None => 8,
                Some(flags) if flags & 0x04 != 0 => 6,
                Some(_) => 4,
            };
            // A version 2 block may end in a gap smaller than a message prefix.
            while c.remaining() >= prefix {
                let (kind, size, flags) = if v2_flags.is_none() {
                    let fields = (c.u16()?, c.u16()? as usize, c.u8()?);
                    c.skip(3)?;
                    fields
                } else {
                    let fields = (u16::from(c.u8()?), c.u16()? as usize, c.u8()?);
                    c.skip(prefix - 4)?; // creation order
                    fields
                };
                let body = c.bytes(size)?;
                if v2_flags.is_none() {
                    // Sizes are normally already multiples of 8; tolerate a missing final pad.
                    c.skip((pad8(size) - size).min(c.remaining()))?;
                }
                if kind != MSG_CONTINUATION {
                    messages.push(Message {
                        kind,
                        shared: flags & 0x02 != 0,
                        body: body.to_vec(),
                    });
                    continue;
                }
                let mut b = Cursor::new(body);
                let (mut offset, mut size) = (b.u64()?, b.u64()?);
                if v2_flags.is_some() {
                    if size < 8 || self.read_at(offset, 4)? != b"OCHK" {
                        return format_err("invalid object header continuation");
                    }
                    // Drop the signature and the trailing checksum.
                    offset += 4;
                    size -= 8;
                }
                blocks.push((offset, size));
            }
        }
        Ok(messages)
    }

    /// Links of a group as `(name, object header address)`; soft links get `UNDEFINED`.
    fn links(&self, address: u64, path: &str) -> Result<Vec<(String, u64)>> {
        let messages = self.messages(address)?;
        if let Some(m) = messages.iter().find(|m| m.kind == MSG_SYMBOL_TABLE) {
            let mut c = Cursor::new(&m.body);
            let (btree, heap) = (c.u64()?, c.u64()?);
            let names = self.local_heap(heap)?;
            let mut links = Vec::new();
            self.walk_btree(btree, None, &names, &mut links)?;
            return Ok(links);
        }
        let mut links = Vec::new();
        for m in messages.iter().filter(|m| m.kind == MSG_LINK) {
            links.push(parse_link(&m.body)?);
        }
        const MSG_LINK_INFO: u16 = 0x0002;
        match messages.iter().find(|m| m.kind == MSG_LINK_INFO) {
            Some(info) => {
                let mut c = Cursor::new(&info.body);
                c.skip(1)?;
                let has_order = c.u8()? & 1 != 0;
                c.skip(if has_order { 8 } else { 0 })?;
                if c.u64()? != UNDEFINED {
                    return unsupported(format!("{path}: densely stored links"));
                }
                Ok(links)
            }
            None if links.is_empty() => format_err(format!("{path}: not a group")),
            None => Ok(links),
        }
    }

    /// Data segment of a local heap.
    fn local_heap(&self, address: u64) -> Result<Vec<u8>> {
        let head = self.read_at(address, 32)?;
        if head[..4] != *b"HEAP" {
            return format_err("missing local heap signature");
        }
        self.read_at(le_uint(&head[24..32]), le_uint(&head[8..16]))
    }

    /// Collects the entries below a version 1 group B-tree node, in name order.
    ///
    /// `parent_level` forces levels to decrease, which bounds the recursion.
    fn walk_btree(
        &self,
        address: u64,
        parent_level: Option<u8>,
        names: &[u8],
        links: &mut Vec<(String, u64)>,
    ) -> Result<()> {
        let head = self.read_at(address, 24)?;
        if head[..4] != *b"TREE" || head[4] != 0 {
            return format_err("invalid group B-tree node");
        }
        let level = head[5];
        if parent_level.is_some_and(|p| level + 1 != p) {
            return format_err("inconsistent B-tree levels");
        }
        let entries = le_uint(&head[6..8]);
        // key[0], child[0], key[1], child[1], ..., key[entries]
        let body = self.read_at(address + 24, entries * 16)?;
        for pair in body.as_chunks::<16>().0 {
            let child = le_uint(&pair[8..]);
            if level > 0 {
                self.walk_btree(child, Some(level), names, links)?;
            } else {
                self.symbol_node(child, names, links)?;
            }
        }
        Ok(())
    }

    fn symbol_node(
        &self,
        address: u64,
        names: &[u8],
        links: &mut Vec<(String, u64)>,
    ) -> Result<()> {
        let head = self.read_at(address, 8)?;
        if head[..4] != *b"SNOD" {
            return format_err("missing symbol table node signature");
        }
        let body = self.read_at(address + 8, le_uint(&head[6..8]) * 40)?;
        for entry in body.as_chunks::<40>().0 {
            let name_offset = le_uint(&entry[..8]);
            let name = usize::try_from(name_offset)
                .ok()
                .and_then(|o| names.get(o..))
                .ok_or_else(|| Hdf5Error::Format("link name outside its heap".into()))?;
            let is_soft = le_uint(&entry[16..20]) == 2;
            let target = if is_soft {
                UNDEFINED
            } else {
                le_uint(&entry[8..16])
            };
            links.push((c_string(name), target));
        }
        Ok(())
    }
}

/// Parses a version 2 group link message.
fn parse_link(body: &[u8]) -> Result<(String, u64)> {
    let mut c = Cursor::new(body);
    if c.u8()? != 1 {
        return unsupported("link message version");
    }
    let flags = c.u8()?;
    let hard = flags & 0x08 == 0 || c.u8()? == 0;
    c.skip(if flags & 0x04 != 0 { 8 } else { 0 })?; // creation order
    c.skip(if flags & 0x10 != 0 { 1 } else { 0 })?; // character set
    let name_size = c.uint(1 << (flags & 0x03))? as usize;
    let name = String::from_utf8_lossy(c.bytes(name_size)?).into_owned();
    Ok((name, if hard { c.u64()? } else { UNDEFINED }))
}

/// One nuclide of an OpenMC neutron library. Clones share the open file.
#[derive(Debug, Clone)]
pub struct EndfNuclide {
    /// Name of the nuclide group, e.g. `U238` or `Am242_m1`.
    pub name: String,
    /// Mass number.
    pub a: u32,
    /// Atomic number.
    pub z: u32,
    /// Metastable state; 0 is the ground state.
    pub metastable: u32,
    /// Atomic weight ratio: nuclide mass over neutron mass.
    pub awr: f64,
    file: Arc<Hdf5File>,
}

impl EndfNuclide {
    /// Opens a library file holding a single nuclide.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let file = Hdf5File::open(path)?;
        let mut groups = file.list_group("/")?;
        let name = match (groups.pop(), groups.is_empty()) {
            (Some(name), true) => name,
            _ => return format_err("expected exactly one nuclide group"),
        };
        let root = format!("/{name}");
        let attr = |key: &str| {
            u32::try_from(file.read_attr_i64(&root, key)?)
                .map_err(|_| Hdf5Error::Format(format!("{root}: invalid {key}")))
        };
        let (a, z, metastable) = (attr("A")?, attr("Z")?, attr("metastable")?);
        let awr = file.read_attr_f64(&root, "atomic_weight_ratio")?;
        Ok(Self {
            name,
            a,
            z,
            metastable,
            awr,
            file: Arc::new(file),
        })
    }

    /// Temperature labels with an energy grid, sorted by temperature.
    pub fn available_temperatures(&self) -> Result<Vec<String>> {
        self.temperatures_in(&format!("/{}/energy", self.name))
    }

    /// Thermal energy kT in eV; `0K` is not stored in the library and gives 0.
    pub fn kt_ev(&self, temp_label: &str) -> Result<f64> {
        if temp_label == "0K" {
            return Ok(0.0);
        }
        self.file
            .read_f64_scalar(&format!("/{}/kTs/{temp_label}", self.name))
    }

    /// Energy grid in eV shared by all reactions at a temperature.
    pub fn energy_grid(&self, temp_label: &str) -> Result<Vec<f64>> {
        self.file
            .read_f64_vec(&format!("/{}/energy/{temp_label}", self.name))
    }

    /// Sorted MT numbers of the stored reactions.
    pub fn list_reaction_mts(&self) -> Result<Vec<u32>> {
        let mut mts: Vec<u32> = self
            .file
            .list_group(&format!("/{}/reactions", self.name))?
            .iter()
            .filter_map(|n| n.strip_prefix("reaction_")?.parse().ok())
            .collect();
        mts.sort_unstable();
        Ok(mts)
    }

    /// Temperature labels at which a reaction is tabulated, sorted by temperature.
    pub fn reaction_temperatures(&self, mt: u32) -> Result<Vec<String>> {
        self.temperatures_in(&self.reaction_path(mt))
    }

    /// Reaction Q value in eV.
    pub fn reaction_q_value(&self, mt: u32) -> Result<f64> {
        self.file.read_attr_f64(&self.reaction_path(mt), "Q_value")
    }

    /// Threshold index into the energy grid, and cross sections in barns from there on.
    pub fn reaction_xs(&self, mt: u32, temp_label: &str) -> Result<(usize, Vec<f64>)> {
        let path = format!("{}/{temp_label}/xs", self.reaction_path(mt));
        let xs = self.file.read_f64_vec(&path)?;
        let threshold = match self.file.read_attr_i64(&path, "threshold_idx") {
            Ok(i) => usize::try_from(i)
                .map_err(|_| Hdf5Error::Format(format!("{path}: threshold_idx is {i}")))?,
            Err(Hdf5Error::NotFound(_)) => 0,
            Err(e) => return Err(e),
        };
        Ok((threshold, xs))
    }

    /// Energies in eV and matching cross sections in barns, starting at the threshold.
    pub fn reaction_full_grid(&self, mt: u32, temp_label: &str) -> Result<(Vec<f64>, Vec<f64>)> {
        let (threshold, xs) = self.reaction_xs(mt, temp_label)?;
        let mut energies = self.energy_grid(temp_label)?;
        if threshold.checked_add(xs.len()) != Some(energies.len()) {
            return format_err(format!(
                "{} MT {mt} at {temp_label}: threshold {threshold} + {} points do not match \
                 the grid of {}",
                self.name,
                xs.len(),
                energies.len()
            ));
        }
        energies.drain(..threshold);
        Ok((energies, xs))
    }

    fn reaction_path(&self, mt: u32) -> String {
        format!("/{}/reactions/reaction_{mt:03}", self.name)
    }

    fn temperatures_in(&self, group: &str) -> Result<Vec<String>> {
        let mut found: Vec<(f64, String)> = self
            .file
            .list_group(group)?
            .into_iter()
            .filter_map(|label| {
                let kelvin: f64 = label.strip_suffix('K')?.parse().ok()?;
                Some((kelvin, label))
            })
            .collect();
        found.sort_by(|a, b| a.0.total_cmp(&b.0));
        Ok(found.into_iter().map(|(_, label)| label).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    /// Path of a library file, or `None` (test is skipped) when the data is not installed.
    fn library(name: &str) -> Option<PathBuf> {
        let path = PathBuf::from(std::env::var_os("HOME")?)
            .join("openmc/data/endfb-viii.0-hdf5/neutron")
            .join(name);
        if path.exists() {
            return Some(path);
        }
        eprintln!("skipped: {} not found", path.display());
        None
    }

    #[test]
    fn u238_metadata_and_tables() {
        let Some(path) = library("U238.h5") else {
            return;
        };
        let u = EndfNuclide::open(path).unwrap();
        assert_eq!(
            (u.name.as_str(), u.a, u.z, u.metastable),
            ("U238", 238, 92, 0)
        );
        assert_eq!(u.awr, 236.0058);
        let temperatures = ["0K", "250K", "294K", "600K", "900K", "1200K", "2500K"];
        assert_eq!(u.available_temperatures().unwrap(), temperatures);
        assert_eq!(u.reaction_temperatures(2).unwrap(), temperatures);
        assert_eq!(u.reaction_temperatures(102).unwrap(), temperatures[1..]);
        assert_eq!(u.kt_ev("0K").unwrap(), 0.0);
        assert!((u.kt_ev("294K").unwrap() - 0.0253).abs() < 1e-15);
        assert!((u.kt_ev("1200K").unwrap() - 0.10341).abs() < 1e-15);

        let e0 = u.energy_grid("0K").unwrap();
        assert_eq!(e0.len(), 448_168);
        assert_eq!((e0[0], e0[e0.len() - 1]), (1e-5, 3e7));
        assert!(e0.windows(2).all(|w| w[0] <= w[1]));

        let ends = |mt, t| {
            let (i, xs) = u.reaction_xs(mt, t).unwrap();
            (i, xs.len(), xs[0], xs[xs.len() - 1])
        };
        assert_eq!(ends(2, "0K"), (0, 448_168, 9.223739, 2.95744));
        assert_eq!(ends(102, "294K"), (0, 155_207, 134.5561, 4.61539e-5));
        assert_eq!(ends(18, "294K"), (0, 155_207, 9.290544e-4, 1.6673));
        assert_eq!(ends(16, "294K"), (155_167, 40, 0.0, 0.1101275));
        assert_eq!(u.reaction_q_value(102).unwrap(), 4_806_430.0);

        let (e, xs) = u.reaction_full_grid(16, "294K").unwrap();
        assert_eq!((e.len(), xs.len()), (40, 40));
        assert_eq!(e[39], 3e7);
        let mts = u.list_reaction_mts().unwrap();
        assert!(mts.windows(2).all(|w| w[0] < w[1]));
        assert!([2, 16, 18, 102].iter().all(|mt| mts.contains(mt)));
    }

    #[test]
    fn fissile_nuclides_are_consistent() {
        for (file, name, a, z) in [("U235.h5", "U235", 235, 92), ("Pu239.h5", "Pu239", 239, 94)] {
            let Some(path) = library(file) else {
                return;
            };
            let n = EndfNuclide::open(path).unwrap();
            assert_eq!((n.name.as_str(), n.a, n.z), (name, a, z));
            assert!((n.awr - f64::from(a)).abs() < 3.0);
            for mt in n.list_reaction_mts().unwrap() {
                for t in n.reaction_temperatures(mt).unwrap() {
                    let (e, xs) = n.reaction_full_grid(mt, &t).unwrap();
                    assert_eq!(e.len(), xs.len());
                    assert!(xs.iter().all(|x| x.is_finite()), "{name} MT {mt} {t}");
                }
            }
            let (e, xs) = n.reaction_full_grid(18, "294K").unwrap();
            let i = e.partition_point(|&e| e < 0.0253);
            assert!((500.0..800.0).contains(&xs[i]), "{name}: {}", xs[i]);
        }
    }

    #[test]
    fn low_level_access_and_errors() {
        let Some(path) = library("U238.h5") else {
            return;
        };
        let f = Hdf5File::open(path).unwrap();
        assert_eq!(f.list_group("/").unwrap(), ["U238"]);
        assert_eq!(f.read_attr_string("/", "filetype").unwrap(), "data_neutron");
        assert_eq!(
            f.read_attr_string("/U238/reactions/reaction_102", "label")
                .unwrap(),
            "(n,gamma)"
        );
        assert_eq!(f.read_attr_f64("U238", "Z").unwrap(), 92.0);
        assert!(f.exists("/") && f.exists("/U238/energy/0K") && !f.exists("/U238/nope"));
        assert!(matches!(
            f.read_f64_vec("/U238/nope"),
            Err(Hdf5Error::NotFound(_))
        ));
        assert!(matches!(f.read_f64_vec("/U238"), Err(Hdf5Error::Format(_))));
        assert!(matches!(
            f.list_group("/U238/energy/0K"),
            Err(Hdf5Error::Format(_))
        ));
        assert!(matches!(
            f.read_attr_i64("/U238", "nope"),
            Err(Hdf5Error::NotFound(_))
        ));
        assert!(matches!(
            f.read_attr_i64("/U238", "atomic_weight_ratio"),
            Err(Hdf5Error::Format(_))
        ));
        // `version` is a two-element attribute.
        assert!(matches!(
            f.read_attr_i64("/", "version"),
            Err(Hdf5Error::Format(_))
        ));
    }

    #[test]
    fn missing_file_is_an_io_error() {
        assert!(matches!(
            Hdf5File::open("/no/such/file.h5"),
            Err(Hdf5Error::Io(_))
        ));
    }

    #[test]
    fn attribute_versions_differ_in_padding() {
        let datatype = [0x10, 0x08, 0, 0, 4, 0, 0, 0, 0, 0, 32, 0]; // signed 32-bit
        let build = |version: u8| {
            let mut b = vec![version, 0, 3, 0, 12, 0, 8, 0];
            if version == 3 {
                b.push(0);
            }
            let pad = |b: &mut Vec<u8>, n: usize| {
                if version == 1 {
                    b.resize(b.len() + pad8(n) - n, 0);
                }
            };
            b.extend(b"ab\0");
            pad(&mut b, 3);
            b.extend(datatype);
            pad(&mut b, 12);
            b.extend([1, 0, 0, 0, 0, 0, 0, 0]);
            b.extend((-7i32).to_le_bytes());
            b
        };
        for version in 1..=3 {
            let attr = Attribute::parse(&build(version)).unwrap();
            assert_eq!(attr.name, "ab");
            let (datatype, raw) = attr.single().unwrap();
            assert_eq!(datatype.to_i64(raw).unwrap(), -7);
            assert_eq!(datatype.to_f64(raw).unwrap(), -7.0);
        }
        assert!(Attribute::parse(&build(1)[..20]).is_err());
    }
}
