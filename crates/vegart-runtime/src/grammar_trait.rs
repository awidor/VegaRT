use vegart_core::sampling::GrammarBitmask;
use vegart_core::{Result, TokenId};

/// Distinct lifecycle state of a `GrammarConstraint`, explicitly separating normal terminal
/// completion (e.g., `NoExtension` / `EndOfSentence`) from internal parser/lexer failures.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GrammarStatus {
    /// Grammar is active and expects further tokens.
    Active,
    /// Grammar has reached a valid terminal stop state (complete structured output).
    TerminalStop,
    /// Grammar entered an unrecoverable error or complexity-limit failure state.
    Error(String),
}

/// Engine-side trait for in-process structured output constraints (implemented by
/// `vegart-server`'s native Rust `llguidance` wrapper and deterministic test matchers).
///
/// Supports deep cloning into a disposable lookahead matcher so speculative draft verification
/// (`SoloPw2` and `BatchPiped`) NEVER mutates or poisons the committed matcher state even when
/// a rejected draft branch triggers a parser error or scans EOS without pushing token history.
pub trait GrammarConstraint: Send + std::fmt::Debug {
    /// Clone this constraint into an independent disposable copy for speculative lookahead.
    fn clone_box(&self) -> Box<dyn GrammarConstraint>;

    /// Compute the allowed-token bitmask over `vocab_size` at the current parser state.
    fn compute_mask(&mut self, vocab_size: usize) -> Result<GrammarBitmask>;

    /// Advance the parser state by committing `token`.
    fn accept_token(&mut self, token: TokenId) -> Result<()>;

    /// Try to advance by `token`. Returns `Ok(true)` if accepted into the parser state,
    /// `Ok(false)` if disallowed (leaving parser state unchanged).
    fn try_accept_token(&mut self, token: TokenId) -> Result<bool>;

    /// Roll back `n_tokens` previously accepted tokens.
    fn rollback(&mut self, n_tokens: usize) -> Result<()>;

    /// Propose forced fast-forward (`compute_ff_tokens`) token chain when the grammar leaves
    /// only deterministic forced bytes/tokens at the current state.
    ///
    /// Callers MUST verify every returned token against the effective EOS-policy singleton mask
    /// and run the target model forward over `[seed, ff_0, ...]` so KV, GDN, and exact logprobs
    /// remain 100% bitwise identical to single-token generation.
    fn compute_ff_tokens(&mut self) -> Vec<TokenId> {
        Vec::new()
    }

    /// Return the precise parser lifecycle status (distinguishing clean stop vs error).
    fn status(&self) -> GrammarStatus {
        if self.is_stopped() {
            GrammarStatus::TerminalStop
        } else {
            GrammarStatus::Active
        }
    }

    /// Returns `true` when the grammar has reached a terminal state (either clean stop or error).
    fn is_stopped(&self) -> bool;
}
