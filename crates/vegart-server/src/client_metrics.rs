//! Fixed numeric groups, no client-provided labels and no persisted request data.
use std::collections::BTreeMap;
use std::net::{IpAddr, SocketAddr};
use std::sync::Arc;

use axum::extract::{ConnectInfo, Request, State};
use axum::http::{Method, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use axum::Json;
use vegart_runtime::client_stats::{CURRENT, Group, TTFT_MS};

#[derive(Clone, Debug)]
pub(crate) struct Groups {
    peers: BTreeMap<IpAddr, u8>,
    counts: BTreeMap<u8, Arc<Group>>,
}

impl Groups {
    pub(crate) fn new(peers: BTreeMap<IpAddr, u8>) -> Self {
        let counts = peers.values().copied().chain([0])
            .map(|id| (id, Arc::new(Group::default()))).collect();
        Self { peers, counts }
    }

    fn group(&self, req: &Request) -> Arc<Group> {
        let id = req.extensions().get::<ConnectInfo<SocketAddr>>()
            .and_then(|peer| self.peers.get(&peer.0.ip())).copied().unwrap_or(0);
        self.counts[&id].clone()
    }
}

pub(crate) async fn count(
    State(groups): State<Arc<Groups>>, req: Request, next: Next,
) -> Response {
    if req.method() != Method::POST || !matches!(req.uri().path(),
        "/v1/chat/completions" | "/v1/completions" | "/v1/messages" |
        "/v1/responses" | "/v1/decisions" | "/v1/systemone")
    {
        return next.run(req).await;
    }
    let g = groups.group(&req);
    let response = CURRENT.scope(g.clone(), next.run(req)).await;
    g.response(!response.status().is_success());
    response
}

pub(crate) async fn read(State(groups): State<Arc<Groups>>, req: Request) -> Response {
    let local = req.extensions().get::<ConnectInfo<SocketAddr>>()
        .is_some_and(|peer| peer.0.ip().is_loopback());
    if !local || req.headers().contains_key("origin") {
        return StatusCode::NOT_FOUND.into_response();
    }
    let data: BTreeMap<_, _> = groups.counts.iter()
        .map(|(id, counter)| (*id, counter.snapshot())).collect();
    Json(serde_json::json!({"ttft_ms_bounds": TTFT_MS, "groups": data})).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn remote_cannot_read_or_spoof_groups_and_unknown_peers_share_one_counter() {
        let addr: SocketAddr = "192.0.2.1:8123".parse().unwrap();
        let groups = Arc::new(Groups::new(BTreeMap::from([(addr.ip(), 2)])));
        let mut req = Request::new(axum::body::Body::empty());
        req.headers_mut().insert("x-forwarded-for", "192.0.2.1".parse().unwrap());
        groups.group(&req).response(true);
        assert_eq!(groups.counts[&0].snapshot().http_errors, 1);
        req.extensions_mut().insert(ConnectInfo(addr));
        groups.group(&req).response(false);
        assert_eq!(groups.counts[&2].snapshot().requests, 1);
        assert_eq!(read(State(groups.clone()), req).await.status(), StatusCode::NOT_FOUND);
        let mut local = Request::new(axum::body::Body::empty());
        local.extensions_mut().insert(ConnectInfo("127.0.0.1:9000".parse::<SocketAddr>().unwrap()));
        let response = read(State(groups), local).await;
        assert_eq!(response.status(), StatusCode::OK);
        let data = axum::body::to_bytes(response.into_body(), 8192).await.unwrap();
        assert!(!String::from_utf8_lossy(&data).contains("192.0.2.1"));
    }
}
