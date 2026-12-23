pub mod dl {
    pub mod engine {
        pub mod v1 {
            include!(concat!(env!("OUT_DIR"), "/dl.engine.v1.rs"));
        }
    }
}
pub mod google {
    pub mod rpc {
        include!(concat!(env!("OUT_DIR"), "/google.rpc.rs"));
    }
}
pub mod onnx {
    include!(concat!(env!("OUT_DIR"), "/onnx.rs"));
}
