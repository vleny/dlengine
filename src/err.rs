use crate::pb;
use prost::encoding::{self, WireType};

const ENGINE_ERROR_TYPE_URL: &str = "type.googleapis.com/dl.engine.v1.EngineError";

#[inline]
fn str_field_len(tag: u32, value: &str) -> usize {
    encoding::key_len(tag) + encoding::encoded_len_varint(value.len() as u64) + value.len()
}

#[inline]
fn put_str_field(tag: u32, value: &str, buf: &mut Vec<u8>) {
    encoding::encode_key(tag, WireType::LengthDelimited, buf);
    encoding::encode_varint(value.len() as u64, buf);
    buf.extend_from_slice(value.as_bytes());
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Code {
    ModelNotLoaded,
    Sha256Mismatch,
    ModelIdConflict,
    UnknownProfile,
    PackageInvalid,
    PayloadTooLarge,
    InputMismatch,
    BadInput,
    EngineUnavailable,
    ModelFailed,
    CollectionNotFound,
    CollectionConflict,
    ResponseTooLarge,
    UnsupportedInputSize,
    UnsupportedProfile,
    UnsupportedOpset,
    UnsupportedPrecision,
}

impl Code {
    pub fn proto(self) -> pb::ErrorCode {
        match self {
            Code::ModelNotLoaded => pb::ErrorCode::ModelNotLoaded,
            Code::Sha256Mismatch => pb::ErrorCode::Sha256Mismatch,
            Code::ModelIdConflict => pb::ErrorCode::ModelIdConflict,
            Code::UnknownProfile => pb::ErrorCode::UnknownProfile,
            Code::PackageInvalid => pb::ErrorCode::PackageInvalid,
            Code::PayloadTooLarge => pb::ErrorCode::PayloadTooLarge,
            Code::InputMismatch => pb::ErrorCode::InputMismatch,
            Code::BadInput => pb::ErrorCode::BadInput,
            Code::EngineUnavailable => pb::ErrorCode::EngineUnavailable,
            Code::ModelFailed => pb::ErrorCode::ModelFailed,
            Code::CollectionNotFound => pb::ErrorCode::CollectionNotFound,
            Code::CollectionConflict => pb::ErrorCode::CollectionConflict,
            Code::ResponseTooLarge => pb::ErrorCode::ResponseTooLarge,
            Code::UnsupportedInputSize => pb::ErrorCode::UnsupportedInputSize,
            Code::UnsupportedProfile => pb::ErrorCode::UnsupportedProfile,
            Code::UnsupportedOpset => pb::ErrorCode::UnsupportedOpset,
            Code::UnsupportedPrecision => pb::ErrorCode::UnsupportedPrecision,
        }
    }

    pub fn grpc(self) -> tonic::Code {
        match self {
            Code::ModelNotLoaded
            | Code::Sha256Mismatch
            | Code::ModelFailed
            | Code::UnsupportedInputSize
            | Code::UnsupportedProfile
            | Code::UnsupportedOpset
            | Code::UnsupportedPrecision => tonic::Code::FailedPrecondition,
            Code::ModelIdConflict | Code::CollectionConflict => tonic::Code::AlreadyExists,
            Code::UnknownProfile | Code::CollectionNotFound => tonic::Code::NotFound,
            Code::PackageInvalid | Code::InputMismatch | Code::BadInput => tonic::Code::InvalidArgument,
            Code::PayloadTooLarge | Code::ResponseTooLarge => tonic::Code::ResourceExhausted,
            Code::EngineUnavailable => tonic::Code::Unavailable,
        }
    }
}

#[derive(Debug, Clone)]
pub struct CErr {
    pub code: Code,
    pub message: String,
    pub field_path: Option<String>,
    pub item_index: Option<u32>,
    /// True when the panic behind this error already emitted its `dlengine::panic` event, so
    /// the terminal inference log does not emit a second event for the same request.
    panic_logged: bool,
}

impl CErr {
    pub fn new(code: Code, msg: impl Into<String>) -> Self {
        Self { code, message: msg.into(), field_path: None, item_index: None, panic_logged: false }
    }
    pub fn path(code: Code, field: impl Into<String>, msg: impl Into<String>) -> Self {
        Self { code, message: msg.into(), field_path: Some(field.into()), item_index: None, panic_logged: false }
    }
    pub(crate) fn mark_panic_logged(mut self) -> Self {
        self.panic_logged = true;
        self
    }
    pub(crate) fn clear_panic_logged(mut self) -> Self {
        self.panic_logged = false;
        self
    }
    pub(crate) fn panic_logged(&self) -> bool {
        self.panic_logged
    }
    pub fn with_item(mut self, idx: u32) -> Self {
        self.item_index = Some(idx);
        self
    }
    pub fn package(field: impl Into<String>, msg: impl Into<String>) -> Self {
        Self::path(Code::PackageInvalid, field, msg)
    }
    pub fn bad(msg: impl Into<String>) -> Self {
        Self::new(Code::BadInput, msg)
    }
    pub fn bad_path(field: impl Into<String>, msg: impl Into<String>) -> Self {
        Self::path(Code::BadInput, field, msg)
    }
    pub fn input_item(idx: u32, msg: impl Into<String>) -> Self {
        Self::new(Code::InputMismatch, msg).with_item(idx)
    }
    pub fn to_engine_error(&self, request_id: &str) -> pb::EngineError {
        pb::EngineError {
            code: self.code.proto() as i32,
            message: self.message.clone(),
            request_id: request_id.to_string(),
            item_index: self.item_index,
        }
    }
    /// Encodes `google.rpc.Status` carrying one `EngineError` detail in a single buffer, matching
    /// the prost wire order of `rpc::Status { code, message, details: [Any { type_url, value }] }`
    /// without materializing intermediate `EngineError`/`Any` values or cloning the message more
    /// than once for `tonic::Status`.
    pub fn to_status(&self, request_id: &str) -> tonic::Status {
        let grpc = self.code.grpc();
        let grpc_code = grpc as i32;
        let ee_code = self.code.proto() as i32;
        let message = self.message.as_str();
        let url = ENGINE_ERROR_TYPE_URL;

        let mut ee_len = encoding::key_len(1) + encoding::encoded_len_varint(ee_code as u64);
        if !message.is_empty() {
            ee_len += str_field_len(2, message);
        }
        if !request_id.is_empty() {
            ee_len += str_field_len(3, request_id);
        }
        if let Some(idx) = self.item_index {
            ee_len += encoding::key_len(4) + encoding::encoded_len_varint(u64::from(idx));
        }
        let any_len = str_field_len(1, url)
            + encoding::key_len(2)
            + encoding::encoded_len_varint(ee_len as u64)
            + ee_len;
        let mut len = encoding::key_len(1) + encoding::encoded_len_varint(grpc_code as u64);
        len += encoding::key_len(3)
            + encoding::encoded_len_varint(any_len as u64)
            + any_len;
        if !message.is_empty() {
            len += str_field_len(2, message);
        }

        let mut buf = Vec::with_capacity(len);
        encoding::int32::encode(1, &grpc_code, &mut buf);
        if !message.is_empty() {
            put_str_field(2, message, &mut buf);
        }
        encoding::encode_key(3, WireType::LengthDelimited, &mut buf);
        encoding::encode_varint(any_len as u64, &mut buf);
        put_str_field(1, url, &mut buf);
        encoding::encode_key(2, WireType::LengthDelimited, &mut buf);
        encoding::encode_varint(ee_len as u64, &mut buf);
        encoding::int32::encode(1, &ee_code, &mut buf);
        if !message.is_empty() {
            put_str_field(2, message, &mut buf);
        }
        if !request_id.is_empty() {
            put_str_field(3, request_id, &mut buf);
        }
        if let Some(idx) = self.item_index {
            encoding::uint32::encode(4, &idx, &mut buf);
        }
        debug_assert_eq!(buf.len(), len);
        tonic::Status::with_details(grpc, self.message.clone(), bytes::Bytes::from(buf))
    }
}

impl std::fmt::Display for CErr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}: {}", self.code, self.message)
    }
}
impl std::error::Error for CErr {}

pub type CResult<T> = Result<T, CErr>;
