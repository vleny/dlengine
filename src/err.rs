use crate::pb;
use crate::proto::google::rpc;
use prost::Message;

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
    pub fn to_status(&self, request_id: &str) -> tonic::Status {
        let ee = self.to_engine_error(request_id);
        let mut buf = Vec::with_capacity(ee.encoded_len());
        let _ = ee.encode(&mut buf);
        let st = rpc::Status {
            code: self.code.grpc() as i32,
            message: self.message.clone(),
            details: vec![prost_types::Any {
                type_url: "type.googleapis.com/dl.engine.v1.EngineError".to_string(),
                value: buf,
            }],
        };
        let mut sbuf = Vec::with_capacity(st.encoded_len());
        let _ = st.encode(&mut sbuf);
        tonic::Status::with_details(self.code.grpc(), self.message.clone(), bytes::Bytes::from(sbuf))
    }
}

impl std::fmt::Display for CErr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}: {}", self.code, self.message)
    }
}
impl std::error::Error for CErr {}

pub type CResult<T> = Result<T, CErr>;
