//! Cross-request dynamic batching tests (issue #34). Requires a local ONNX Runtime library.
//! These tests hold every replica busy, queue concurrent requests in the waiter queue, then
//! release the replicas so the queue head claims one and merges the waiting requests.

mod support;

use dlengine::pb;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Duration;
use support::*;
use tonic::Code;

/// Load the dynamic-batch detection fixture and return the registered slot.
async fn load_dyn_model(srv: &TestServer, c: &mut Client, model_id: &str) -> Arc<dlengine::engine::ModelSlot> {
    let pkgs = tempfile::tempdir().unwrap();
    let path = write_temp_file(pkgs.path(), "dyn.vlenym", &dyn_det_package());
    load_model_path(c, model_id, path.to_str().unwrap()).await.expect("load dynamic model");
    wait_model_ready(c, model_id).await;
    let slot = {
        let models = srv.engine.models.read().unwrap();
        models.get(model_id).expect("registered model").clone()
    };
    slot
}

/// Hold every replica busy so subsequent requests queue in the waiter list.
fn hold_all_replicas(srv: &TestServer, slot: &Arc<dlengine::engine::ModelSlot>) -> Vec<dlengine::engine::ReplicaGuard> {
    let mut guards = Vec::new();
    loop {
        let want = srv.engine.policy.max_replicas;
        if guards.len() >= want {
            break;
        }
        let g = srv.engine.acquire_replica(slot).expect("hold replica");
        guards.push(g);
    }
    guards
}

async fn wait_queued(srv: &TestServer, model_id: &str, expected: usize) {
    let slot = {
        let models = srv.engine.models.read().unwrap();
        models.get(model_id).expect("registered model").clone()
    };
    let ok = wait_until(Duration::from_secs(10), || slot.inner.lock().unwrap().waiters.len() >= expected).await;
    assert!(ok, "expected {expected} queued waiters, got {}", slot.inner.lock().unwrap().waiters.len());
    // Give the blocking handlers a moment to park on the condvar.
    tokio::time::sleep(Duration::from_millis(50)).await;
    let _ = srv;
}

fn uniform_item(v: u8) -> pb::InferItem {
    pixels_item(Some(frame(64, 64, pb::ColorFormat::Rgb, 64 * 3)), vec![v; 64 * 64 * 3])
}

fn bboxes(r: &pb::InferResult) -> Vec<Vec<f32>> {
    r.results
        .iter()
        .map(|item| {
            item.detections
                .iter()
                .flat_map(|d| {
                    let b = d.bbox.as_ref().expect("bbox");
                    [b.x1, b.y1, b.x2, b.y2, d.score]
                })
                .collect()
        })
        .collect()
}

#[tokio::test]
async fn concurrent_requests_batch_and_match_solo_results() {
    require_ort!();
    let srv = TestServer::start().await;
    let mut c = srv.client().await;
    let slot = load_dyn_model(&srv, &mut c, "dyn").await;

    // Solo baselines for two distinct inputs and two distinct param sets.
    let items = [uniform_item(60), uniform_item(180)];
    let req = |id: &str, item: pb::InferItem, params: Vec<pb::Param>| {
        let mut r = infer_request("dyn", Some(id), vec![item]);
        r.params = params;
        r
    };
    let solo_a = unpack_ok(
        c.infer(req("solo-a", items[0].clone(), vec![param_number("conf_threshold", 0.1)]))
            .await
            .unwrap()
            .into_inner(),
    );
    let solo_b = unpack_ok(
        c.infer(req("solo-b", items[1].clone(), vec![param_number("conf_threshold", 0.9)]))
            .await
            .unwrap()
            .into_inner(),
    );
    assert_eq!(srv.engine.batch_executions.load(Ordering::Relaxed), 0);

    let guards = hold_all_replicas(&srv, &slot);
    let before = srv.engine.batch_executions.load(Ordering::Relaxed);
    let mut tasks = Vec::new();
    for (i, item) in [items[0].clone(), items[1].clone()].into_iter().enumerate() {
        let mut client = srv.client().await;
        let params = if i == 0 {
            vec![param_number("conf_threshold", 0.1)]
        } else {
            vec![param_number("conf_threshold", 0.9)]
        };
        let id = format!("batched-{i}");
        tasks.push(tokio::spawn(async move {
            let out = client.infer(req(&id, item, params)).await.expect("infer").into_inner();
            unpack_ok(out)
        }));
    }
    wait_queued(&srv, "dyn", 2).await;
    drop(guards);

    let r0 = tasks.remove(0).await.unwrap();
    let r1 = tasks.remove(0).await.unwrap();
    assert!(srv.engine.batch_executions.load(Ordering::Relaxed) > before, "expected a cross-request batch");
    assert_eq!(bboxes(&r0), bboxes(&solo_a), "request 0 must match solo execution with its own params");
    assert_eq!(bboxes(&r1), bboxes(&solo_b), "request 1 must match solo execution with its own params");
    assert_ne!(bboxes(&r0), bboxes(&r1), "each member's params must apply independently");
    for r in [&r0, &r1] {
        let t = r.timing.as_ref().expect("timing");
        assert!(t.wait_ns > 0);
        assert!(t.infer_ns > 0);
    }
    srv.stop().await;
}

#[tokio::test]
async fn batch_max_items_zero_disables_cross_request_batching() {
    require_ort!();
    let srv = TestServer::start().await;
    let mut c = srv.client().await;
    let slot = load_dyn_model(&srv, &mut c, "dyn").await;
    srv.engine.batch_max_items.store(0, Ordering::Relaxed);

    let guards = hold_all_replicas(&srv, &slot);
    let before = srv.engine.batch_executions.load(Ordering::Relaxed);
    let mut tasks = Vec::new();
    for i in 0..2 {
        let mut client = srv.client().await;
        tasks.push(tokio::spawn(async move {
            let out = client
                .infer(infer_request("dyn", Some(&format!("r{i}")), vec![uniform_item(60)]))
                .await
                .expect("infer")
                .into_inner();
            unpack_ok(out)
        }));
    }
    wait_queued(&srv, "dyn", 2).await;
    drop(guards);
    for t in tasks {
        let r = t.await.unwrap();
        assert_eq!(r.results.len(), 1);
    }
    assert_eq!(srv.engine.batch_executions.load(Ordering::Relaxed), before, "batching must be disabled");
    srv.stop().await;
}

#[tokio::test]
async fn static_batch_model_keeps_existing_behavior() {
    require_ort!();
    let srv = TestServer::start().await;
    let mut c = srv.client().await;
    let pkgs = tempfile::tempdir().unwrap();
    let path = write_temp_file(pkgs.path(), "det.vlenym", &valid_package());
    load_model_path(&mut c, "det", path.to_str().unwrap()).await.expect("load");
    wait_model_ready(&mut c, "det").await;
    let slot = {
        let models = srv.engine.models.read().unwrap();
        models.get("det").unwrap().clone()
    };
    assert!(!slot.graph.batchable);
    let guards = hold_all_replicas(&srv, &slot);
    let mut tasks = Vec::new();
    for i in 0..2 {
        let mut client = srv.client().await;
        tasks.push(tokio::spawn(async move {
            let out = client
                .infer(infer_request("det", Some(&format!("s{i}")), vec![valid_item()]))
                .await
                .expect("infer")
                .into_inner();
            unpack_ok(out)
        }));
    }
    wait_queued(&srv, "det", 2).await;
    drop(guards);
    for t in tasks {
        let r = t.await.unwrap();
        assert_eq!(r.results[0].detections.len(), 2);
    }
    assert_eq!(srv.engine.batch_executions.load(Ordering::Relaxed), 0);
    srv.stop().await;
}

#[tokio::test]
async fn expired_member_does_not_block_other_members() {
    require_ort!();
    let srv = TestServer::start().await;
    let mut c = srv.client().await;
    let slot = load_dyn_model(&srv, &mut c, "dyn").await;

    let guards = hold_all_replicas(&srv, &slot);
    let healthy = {
        let mut client = srv.client().await;
        tokio::spawn(async move {
            let out = client
                .infer(infer_request("dyn", Some("ok"), vec![uniform_item(60)]))
                .await
                .expect("infer")
                .into_inner();
            unpack_ok(out)
        })
    };
    // A request whose gRPC deadline expires while queued behind the busy replicas.
    let mut expiring = {
        let mut client = srv.client().await;
        tokio::spawn(async move {
            let mut req = tonic::Request::new(infer_request("dyn", Some("late"), vec![uniform_item(60)]));
            req.metadata_mut().insert("grpc-timeout", "200m".parse().unwrap());
            client.infer(req).await
        })
    };
    // Wait for the healthy request to queue, then let the deadline-bearing request expire
    // before any replica is released.
    let slot2 = slot.clone();
    let ok = wait_until(Duration::from_secs(10), || {
        !slot2.inner.lock().unwrap().waiters.is_empty()
    })
    .await;
    assert!(ok, "expected a queued waiter");
    let st = tokio::time::timeout(Duration::from_secs(5), &mut expiring)
        .await
        .expect("expired request must finish")
        .unwrap()
        .expect_err("expired request must fail");
    if st.details().is_empty() {
        // tonic enforces `grpc-timeout` at the transport layer; timeouts carry no EngineError detail.
        assert!(
            matches!(st.code(), Code::Cancelled | Code::DeadlineExceeded | Code::Unavailable),
            "unexpected timeout status: {:?} {}",
            st.code(),
            st.message()
        );
    } else {
        assert_engine_error(&st, pb::ErrorCode::EngineUnavailable, Code::Unavailable, "deadline");
    }
    drop(guards);
    let r = healthy.await.unwrap();
    assert_eq!(r.results.len(), 1);
    srv.stop().await;
}

#[tokio::test]
async fn invalid_params_request_fails_alone_while_others_succeed() {
    require_ort!();
    let srv = TestServer::start().await;
    let mut c = srv.client().await;
    let slot = load_dyn_model(&srv, &mut c, "dyn").await;

    let guards = hold_all_replicas(&srv, &slot);
    let good = {
        let mut client = srv.client().await;
        tokio::spawn(async move {
            let out = client
                .infer(infer_request("dyn", Some("good"), vec![uniform_item(60)]))
                .await
                .expect("infer")
                .into_inner();
            unpack_ok(out)
        })
    };
    let bad = {
        let mut client = srv.client().await;
        tokio::spawn(async move {
            let mut r = infer_request("dyn", Some("bad"), vec![uniform_item(60)]);
            r.params = vec![param_number("conf_threshold", 2.0)];
            client.infer(r).await
        })
    };
    wait_queued(&srv, "dyn", 1).await;
    let st = bad.await.unwrap().expect_err("invalid params must fail");
    assert_engine_error(&st, pb::ErrorCode::BadInput, Code::InvalidArgument, "");
    drop(guards);
    let ok = good.await.unwrap();
    assert_eq!(ok.results.len(), 1);
    srv.stop().await;
}
