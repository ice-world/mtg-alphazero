"""Optional lightweight GitHub Issue telemetry reporter for hands-free Colab training monitoring.

Posts compact per-iteration metrics and milestone events (setup, smoke, errors, final transfer eval)
to a single dedicated GitHub Issue using pure stdlib HTTP. Never uploads weights, trajectories, or
large artifacts, and fails open (non-fatal warning) if token lacks `issues:write` or network blips.
"""

from __future__ import annotations

import json
import os
from typing import Any
import urllib.error
import urllib.parse
import urllib.request


class GitHubIssueReporter:
    """Best-effort GitHub Issue telemetry sink for unattended Colab Ultra runs."""

    def __init__(
        self,
        repo: str | None,
        run_name: str,
        token: str | None = None,
        issue_number: int | None = None,
        timeout_sec: float = 15.0,
    ) -> None:
        self.repo = (repo or "").strip()
        self.run_name = run_name
        self.token = (token if token is not None else os.environ.get("GITHUB_TOKEN", "")).strip()
        self.issue_number = int(issue_number) if issue_number else None
        self.timeout_sec = timeout_sec
        self._disabled_reason: str | None = None

    @property
    def enabled(self) -> bool:
        return bool(self.repo and self.token and "/" in self.repo and self._disabled_reason is None)

    def _request(self, method: str, path: str, payload: dict[str, Any] | None = None) -> Any:
        url = f"https://api.github.com{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(
            url,
            data=data,
            method=method,
            headers={
                "Accept": "application/vnd.github+json",
                "Authorization": f"Bearer {self.token}",
                "User-Agent": "mtg-alphazero-telemetry",
                "X-GitHub-Api-Version": "2022-11-28",
                **({"Content-Type": "application/json"} if data is not None else {}),
            },
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw.strip() else {}

    def ensure_issue(self, config_summary: dict[str, Any] | None = None) -> int | None:
        """Find or create the tracking issue for this run_name."""
        if not self.enabled:
            return self.issue_number
        if self.issue_number is not None:
            return self.issue_number

        title = f"[Run Telemetry] {self.run_name}"
        try:
            # Reuse an existing open issue with the exact same title on resume
            existing = self._request("GET", f"/repos/{self.repo}/issues?state=open&per_page=50")
            if isinstance(existing, list):
                for item in existing:
                    if item.get("title") == title and "pull_request" not in item:
                        self.issue_number = int(item["number"])
                        return self.issue_number

            body_lines = [
                f"Automated AlphaZero V3 telemetry log for run **`{self.run_name}`**.",
                "",
                "Only compact per-iteration metrics and milestone summaries are posted here (no weights or trajectories).",
            ]
            if config_summary:
                body_lines += [
                    "",
                    "```json",
                    json.dumps(config_summary, indent=2, ensure_ascii=False),
                    "```",
                ]
            created = self._request(
                "POST",
                f"/repos/{self.repo}/issues",
                {"title": title, "body": "\n".join(body_lines)},
            )
            self.issue_number = int(created["number"])
            print(f"[telemetry] Tracking GitHub issue #{self.issue_number} in {self.repo}", flush=True)
            return self.issue_number
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403, 404):
                self._disabled_reason = f"HTTP {exc.code}"
                print(
                    f"[telemetry] GitHub issue reporting disabled (HTTP {exc.code}; grant Issues: Read & Write to enable).",
                    flush=True,
                )
            else:
                print(f"[telemetry] GitHub issue init failed (HTTP {exc.code}); continuing without telemetry.", flush=True)
            return None
        except Exception as exc:
            print(f"[telemetry] GitHub issue init error ({type(exc).__name__}); continuing without telemetry.", flush=True)
            return None

    def post_comment(self, markdown: str) -> bool:
        """Append a Markdown comment to the tracking issue (best-effort, non-fatal)."""
        if not self.enabled:
            return False
        num = self.ensure_issue()
        if num is None:
            return False
        try:
            self._request("POST", f"/repos/{self.repo}/issues/{num}/comments", {"body": markdown})
            return True
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403):
                self._disabled_reason = f"HTTP {exc.code}"
            print(f"[telemetry] Comment failed (HTTP {exc.code}); continuing.", flush=True)
            return False
        except Exception as exc:
            print(f"[telemetry] Comment error ({type(exc).__name__}); continuing.", flush=True)
            return False

    def post_iteration(self, entry: dict[str, Any]) -> bool:
        """Format and post one AlphaZero iteration summary with anti-collapse alerts."""
        it = entry.get("iter")
        sp = entry.get("selfplay") or {}
        tf = entry.get("train_final") or {}
        ar = entry.get("arena")
        ar_f = entry.get("arena_vs_forge")

        alerts: list[str] = []
        if float(tf.get("pass_prob", 0.0)) > 0.35:
            alerts.append(f"high `pass_prob={tf.get('pass_prob')}`")
        if float(tf.get("avoidable_delegate", 0.0)) > 0.45:
            alerts.append(f"high `avoidable_delegate={tf.get('avoidable_delegate')}`")
        if float(tf.get("mcts_top1_acc", 1.0)) < 0.45:
            alerts.append(f"low `mcts_top1_acc={tf.get('mcts_top1_acc')}`")
        if tf.get("val_games") and (float(tf.get("seat_win_acc", 0.0)) - float(tf.get("val_seat_win_acc", 0.0))) > 0.25:
            alerts.append(
                f"value overfit gap (`train={float(tf.get('seat_win_acc', 0))*100:.1f}%` vs "
                f"`val={float(tf.get('val_seat_win_acc', 0))*100:.1f}%`)"
            )

        fast_info = ""
        if sp.get("fast_games"):
            fast_info = f" [mcts={sp.get('mcts_natural_games', 0)}/{sp.get('mcts_games', 0)}, fast={sp.get('fast_natural_games', 0)}/{sp.get('fast_games', 0)}]"

        lines = [
            f"### Iteration {it} | Stage {sp.get('league_stage', 1)} | Champion `iter_{int(entry.get('champion_iter', 0)):03d}`",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| Self-play natural games | {sp.get('natural_games', 0)}/{sp.get('num_games', 0)}{fast_info} ({sp.get('games_per_hour', 0)} games/hr) |",
            f"| Latest seat win rate (MCTS) | {float(sp.get('latest_seat_win_rate', sp.get('win_rate', 0.0)))*100:.1f}% ({sp.get('latest_seat_wins', sp.get('wins', 0))}/{sp.get('latest_seat_games', sp.get('natural_games', 0))}) |",
            f"| Decisions (searched) | {sp.get('trajectories', 0)} ({sp.get('searched_windows', 0)}) |",
            f"| Policy / Value / AWR loss | {tf.get('policy_loss', 0):.4f} / {tf.get('value_loss', 0):.4f} / {tf.get('awr_loss', 0):.4f} |",
            f"| MCTS Top-1 / 4-Seat Win Acc | {float(tf.get('mcts_top1_acc', 0))*100:.1f}% / {float(tf.get('seat_win_acc', 0))*100:.1f}% |",
            f"| Value V(win) / V(loss) / gap | {tf.get('mean_v_win', 0):+.3f} / {tf.get('mean_v_loss', 0):+.3f} / {tf.get('v_gap', 0):+.3f} |",
        ]
        if tf.get("val_games"):
            lines.append(
                f"| **Held-Out Val ({tf.get('val_games')} games)** | "
                f"seat_acc **{float(tf.get('val_seat_win_acc', 0))*100:.1f}%**, "
                f"v_gap **{tf.get('val_v_gap', 0):+.3f}**, "
                f"val_loss {tf.get('val_value_loss', 0):.4f}, "
                f"top1 {float(tf.get('val_mcts_top1_acc', 0))*100:.1f}% |"
            )
        lines += [
            f"| Avoidable Del / Pass / Ent | {tf.get('avoidable_delegate', 0):.3f} / {tf.get('pass_prob', 0):.3f} / {tf.get('entropy', 0):.3f} |",
            f"| Surfaces Del (pri/atk/blk/ch) | {tf.get('priority_delegate', 0)*100:.1f}% / {tf.get('attack_native', 0)*100:.1f}% / {tf.get('block_native', 0)*100:.1f}% / {tf.get('choice_delegate', 0)*100:.1f}% |",
            f"| `nn_value_weight` / `del_pen` | {entry.get('nn_value_weight', 0):.3f} / {entry.get('delegate_penalty', 0):.2f} |",
        ]
        if ar:
            lines.append(
                f"| Dev Arena vs Champion | {ar.get('cand_win_rate', 0)*100:.1f}% vs {ar.get('base_win_rate', 0)*100:.1f}% "
                f"(diff {ar.get('win_rate_diff', 0)*100:+.1f}pp, pairs={ar.get('complete_pairs', 0)}, promoted={entry.get('promoted')}) |"
            )
        if ar_f:
            lines.append(
                f"| Dev Arena vs Forge | {ar_f.get('cand_win_rate', 0)*100:.1f}% vs {ar_f.get('base_win_rate', 0)*100:.1f}% "
                f"(diff {ar_f.get('win_rate_diff', 0)*100:+.1f}pp, pairs={ar_f.get('complete_pairs', 0)}) |"
            )
        if alerts:
            lines += ["", f"> ⚠️ **Anti-Collapse Watch**: {', '.join(alerts)}"]

        compact = {
            "iter": it,
            "champion_iter": entry.get("champion_iter"),
            "promoted": entry.get("promoted"),
            "nn_value_weight": entry.get("nn_value_weight"),
            "delegate_penalty": entry.get("delegate_penalty"),
            "selfplay": {
                k: sp.get(k)
                for k in (
                    "league_stage", "natural_games", "num_games", "mcts_natural_games", "mcts_games",
                    "fast_natural_games", "fast_games", "latest_seat_win_rate", "fast_seat_win_rate",
                    "trajectories", "searched_windows", "elapsed_sec", "games_per_hour",
                )
            },
            "train_final": tf,
            "arena": ar,
            "arena_vs_forge": ar_f,
        }
        lines += ["", "<details><summary>JSON snapshot</summary>", "", "```json", json.dumps(compact, indent=2), "```", "</details>"]
        return self.post_comment("\n".join(lines))

    def post_event(self, title: str, body: str) -> bool:
        """Post a milestone or error event comment."""
        return self.post_comment(f"### {title}\n\n{body}")
