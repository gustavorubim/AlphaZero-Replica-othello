import os
import uuid
from dataclasses import dataclass, field
from typing import Dict, Any, Generator
import json
import numpy as np
import torch
from flask import (
    Flask,
    jsonify,
    request,
    send_from_directory,
    Response,
    abort,
)

from fullpipe import ConnectFour, Othello, TicTacToe, ResNet, MCTS, Node


app = Flask(__name__)

# Game configuration matching your terminal script
GAME_CONFIGS = {
    "connect_four": {
        "game_class": ConnectFour,
        "model_path": "model_7_ConnectFour.pt",
        "num_res_blocks": 9,
        "num_hidden_channels": 128,
        "mcts_args": {
            'C': 2,
            'num_searches': 600,
            'dirichlet_epsilon': 0.,
            'dirichlet_alpha': 0.3
        }
    },
    "tic_tac_toe": {
        "game_class": TicTacToe,
        "model_path": None,  # Add path if you have a TicTacToe model
        "num_res_blocks": 6,
        "num_hidden_channels": 96,
        "mcts_args": {
            'C': 2,
            'num_searches': 128,
            'dirichlet_epsilon': 0.,
            'dirichlet_alpha': 0.3
        }
    },
    "othello": {
        "game_class": Othello,
        "model_path": None,  # Add path if you have an Othello model
        "num_res_blocks": 12,
        "num_hidden_channels": 160,
        "mcts_args": {
            'C': 2.5,
            'num_searches': 200,
            'dirichlet_epsilon': 0.,
            'dirichlet_alpha': 0.3
        }
    }
}


@dataclass
class GameBundle:
    key: str
    game_proto: Any
    model: ResNet
    mcts: MCTS
    device: torch.device
    mcts_args: Dict[str, Any]


@dataclass
class GameSession:
    session_id: str
    bundle_key: str
    game: Any
    state: np.ndarray
    current_player: int = 1
    human_player: int = 1
    agent_player: int = -1
    terminated: bool = False
    history: list = field(default_factory=list)


def _load_bundle(game_key: str) -> GameBundle:
    """Load game, model, and MCTS - simplified version matching terminal script"""
    config = GAME_CONFIGS[game_key]

    # Create game instance
    game = config["game_class"]()

    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")

    # Create model
    model = ResNet(
        game,
        config["num_res_blocks"],
        config["num_hidden_channels"],
        device
    )

    # Load pre-trained weights if available
    model_path = config["model_path"]
    if model_path and os.path.exists(model_path):
        try:
            model.load_state_dict(torch.load(model_path, map_location=device))
            print(f"[INFO] Loaded model from {model_path}")
        except Exception as e:
            print(f"[WARN] Failed to load model from {model_path}: {e}")
            print("[WARN] Using random weights")
    else:
        if model_path:
            print(f"[WARN] Model file {model_path} not found. Using random weights")
        else:
            print(f"[INFO] No model path specified for {game_key}. Using random weights")

    model.eval()

    # Create MCTS with configured args
    mcts_args = config["mcts_args"].copy()
    mcts = MCTS(game, mcts_args, model)

    return GameBundle(
        key=game_key,
        game_proto=game,
        model=model,
        mcts=mcts,
        device=device,
        mcts_args=mcts_args
    )


BUNDLES: Dict[str, GameBundle] = {}
SESSIONS: Dict[str, GameSession] = {}


def initialize() -> None:
    """Initialize game bundles"""
    global BUNDLES, SESSIONS
    print("[INFO] Initializing game bundles...")
    for game_key in GAME_CONFIGS.keys():
        try:
            BUNDLES[game_key] = _load_bundle(game_key)
            print(f"[INFO] Bundle '{game_key}' initialized successfully")
        except Exception as e:
            print(f"[ERROR] Failed to initialize bundle '{game_key}': {e}")
    SESSIONS = {}


# Initialize immediately so the module is ready
initialize()


# Helper functions
def _serialize_state(state: np.ndarray) -> Dict[str, Any]:
    """Convert state to JSON-serializable format"""
    return {"matrix": state.tolist()}


def _valid_moves_payload(game, state: np.ndarray, current_player: int = 1) -> Dict[str, Any]:
    """Get valid moves for a state"""
    if hasattr(game, "change_perspective"):
        state = game.change_perspective(state, current_player)
    valid = game.get_valid_moves(state)
    return {"mask": valid.tolist()}


def _describe_action(game, action: int) -> str:
    """Human-readable description of an action"""
    if hasattr(game, "pass_action") and action == game.pass_action:
        return "pass"
    if isinstance(game, ConnectFour):
        return f"column {action}"
    row = action // game.column_count
    col = action % game.column_count
    return f"row {row}, col {col}"


def _serialize_tree(node: Node, game, depth: int = 3, max_children: int = 6) -> Dict[str, Any]:
    """Serialize MCTS tree for visualization"""
    value_avg = 0.0
    if node.visit_count > 0:
        value_avg = node.value_sum / node.visit_count

    payload = {
        "action": node.action_taken,
        "action_desc": None if node.action_taken is None else _describe_action(game, node.action_taken),
        "visit_count": node.visit_count,
        "prior": None if node.prior is None else float(node.prior),
        "value_avg": float(value_avg),
        "children": [],
    }

    if depth <= 0 or not node.children:
        return payload

    sorted_children = sorted(
        node.children, key=lambda child: child.visit_count, reverse=True
    )[:max_children]
    payload["children"] = [
        _serialize_tree(child, game, depth - 1, max_children) for child in sorted_children
    ]
    return payload


def _action_probs_from_root(root: Node, game) -> np.ndarray:
    """Extract action probabilities from MCTS root"""
    action_probs = np.zeros(game.action_size)
    for child in root.children:
        action_probs[child.action_taken] = child.visit_count
    if np.sum(action_probs) > 0:
        action_probs /= np.sum(action_probs)
    return action_probs


def _ensure_session(session_id: str) -> GameSession:
    """Get session or abort with 404"""
    session = SESSIONS.get(session_id)
    if session is None:
        abort(404, description="Session not found.")
    return session


def _ensure_turn(session: GameSession, expected_player: int):
    """Validate it's the expected player's turn"""
    if session.terminated:
        abort(400, description="Game already finished.")
    if session.current_player != expected_player:
        abort(400, description="Not the expected player's turn.")


def _create_session(game_key: str, human_first: bool = True) -> GameSession:
    """Create a new game session"""
    if game_key not in BUNDLES:
        abort(400, description=f"Unknown game: {game_key}")

    bundle = BUNDLES[game_key]
    game = GAME_CONFIGS[game_key]["game_class"]()
    state = game.get_initial_state()
    session_id = uuid.uuid4().hex

    session = GameSession(
        session_id=session_id,
        bundle_key=game_key,
        game=game,
        state=state,
        current_player=1 if human_first else -1,
        human_player=1 if human_first else -1,
        agent_player=-1 if human_first else 1,
    )
    SESSIONS[session_id] = session
    return session


@app.route("/")
def index():
    return send_from_directory(".", "index.html")


@app.route("/api/games", methods=["GET"])
def api_games():
    """List available games"""
    games = []
    for key, bundle in BUNDLES.items():
        proto = bundle.game_proto
        games.append({
            "key": key,
            "label": repr(proto),
            "rows": proto.row_count,
            "cols": proto.column_count,
            "action_size": proto.action_size,
        })
    return jsonify({"games": games})


@app.route("/api/session", methods=["POST"])
def api_session():
    """Create a new game session"""
    payload = request.get_json(force=True)
    game_key = payload.get("game")
    if game_key not in BUNDLES:
        abort(400, description="Unsupported game.")

    human_first = bool(payload.get("human_first", True))
    session = _create_session(game_key, human_first=human_first)
    bundle = BUNDLES[game_key]

    return jsonify({
        "session_id": session.session_id,
        "game": game_key,
        "state": _serialize_state(session.state),
        "current_player": session.current_player,
        "human_player": session.human_player,
        "agent_player": session.agent_player,
        "valid_moves": _valid_moves_payload(session.game, session.state, session.current_player),
        "message": f"New {repr(bundle.game_proto)} session created.",
    })


@app.route("/api/player_move", methods=["POST"])
def api_player_move():
    """Handle human player move"""
    payload = request.get_json(force=True)
    session_id = payload.get("session_id")
    action = payload.get("action")
    if session_id is None or action is None:
        abort(400, description="Missing session_id or action.")

    session = _ensure_session(session_id)
    _ensure_turn(session, session.human_player)

    perspective_state = session.game.change_perspective(session.state, session.current_player)
    valid_moves = session.game.get_valid_moves(perspective_state)
    if action < 0 or action >= session.game.action_size or valid_moves[action] == 0:
        abort(400, description="Invalid action.")

    new_state = session.game.get_next_state(session.state.copy(), action, session.human_player)
    value, terminated = session.game.get_value_and_terminated(new_state, action, session.human_player)

    session.state = new_state
    session.history.append(("human", action))
    session.terminated = terminated

    if terminated:
        session.current_player = 0
    else:
        session.current_player = session.game.get_opponent(session.current_player)

    winner = None
    if terminated:
        if value == 1:
            winner = "human"
        elif value == -1:
            winner = "agent"
        else:
            winner = "draw"

    return jsonify({
        "state": _serialize_state(session.state),
        "valid_moves": _valid_moves_payload(session.game, session.state, session.current_player),
        "terminated": terminated,
        "winner": winner,
        "current_player": session.current_player,
        "message": "Move recorded.",
    })


def _mcts_stream(session: GameSession, num_searches: int, max_depth: int = 3) -> Generator[str, None, None]:
    """
    Run MCTS search and stream results
    Similar to the terminal script approach
    """
    bundle = BUNDLES[session.bundle_key]
    model = bundle.model
    mcts_args = bundle.mcts_args.copy()
    mcts_args['num_searches'] = num_searches

    # Change perspective to agent's view (matching terminal script)
    neutral_state = session.game.change_perspective(session.state.copy(), session.current_player)

    with torch.no_grad():
        # Initialize root node
        root = Node(session.game, mcts_args, neutral_state, visit_count=1)

        # Get initial policy from model
        policy, _ = model(
            torch.tensor(
                session.game.get_encoded_state(neutral_state),
                device=model.device
            ).unsqueeze(0)
        )
        policy = torch.softmax(policy, dim=1).squeeze(0).detach().cpu().numpy()

        # Apply valid moves mask
        valid_moves = session.game.get_valid_moves(neutral_state)
        policy *= valid_moves
        policy_sum = np.sum(policy)
        if policy_sum > 0:
            policy /= policy_sum
        else:
            # Fallback to uniform distribution over valid moves
            valid_sum = np.sum(valid_moves)
            if valid_sum > 0:
                policy = valid_moves / valid_sum
            else:
                policy = np.ones_like(policy) / len(policy)

        root.expand(policy)

        # Send initial state
        initial_payload = {
            "iteration": 0,
            "tree": _serialize_tree(root, session.game, depth=max_depth),
            "action_probs": _action_probs_from_root(root, session.game).tolist(),
        }
        yield f"event: update\ndata: {json.dumps(initial_payload)}\n\n"

        # Run MCTS iterations
        for iteration in range(1, num_searches + 1):
            node = root

            # Selection: traverse to leaf
            while node.is_fully_expanded():
                node = node.select()

            # Check if terminal
            value, is_terminal = session.game.get_value_and_terminated(node.state, node.action_taken, player=-1)
            value = session.game.get_opponent_value(value)

            if not is_terminal:
                # Expansion and evaluation
                policy, value_tensor = model(
                    torch.tensor(
                        session.game.get_encoded_state(node.state),
                        device=model.device
                    ).unsqueeze(0)
                )
                policy = torch.softmax(policy, dim=1).squeeze(0).detach().cpu().numpy()

                # Apply valid moves mask
                node_valid_moves = session.game.get_valid_moves(node.state)
                policy *= node_valid_moves
                policy_sum = np.sum(policy)
                if policy_sum > 0:
                    policy /= policy_sum
                else:
                    valid_sum = np.sum(node_valid_moves)
                    if valid_sum > 0:
                        policy = node_valid_moves / valid_sum
                    else:
                        policy = np.ones_like(policy) / len(policy)

                node.expand(policy)
                value = value_tensor.item()

            # Backpropagation
            node.backpropagate(value)

            # Stream update
            update_payload = {
                "iteration": iteration,
                "tree": _serialize_tree(root, session.game, depth=max_depth),
                "action_probs": _action_probs_from_root(root, session.game).tolist(),
            }
            yield f"event: update\ndata: {json.dumps(update_payload)}\n\n"

        # Get final action (matching terminal script: argmax of mcts_probs)
        final_policy = _action_probs_from_root(root, session.game)
        best_action = int(np.argmax(final_policy))

        # Commit the agent's action
        result_payload = _commit_agent_action(session, best_action, final_policy)
        yield f"event: final\ndata: {json.dumps(result_payload)}\n\n"


def _commit_agent_action(session: GameSession, action: int, action_probs: np.ndarray) -> Dict[str, Any]:
    """Apply agent's action to the game state"""
    new_state = session.game.get_next_state(session.state.copy(), action, session.agent_player)
    value, terminated = session.game.get_value_and_terminated(new_state, action, session.agent_player)

    session.state = new_state
    session.terminated = terminated
    session.history.append(("agent", action))

    winner = None
    if terminated:
        if value == 1:
            winner = "agent"
        elif value == -1:
            winner = "human"
        else:
            winner = "draw"
        session.current_player = 0
    else:
        session.current_player = session.game.get_opponent(session.current_player)

    return {
        "action": action,
        "action_desc": _describe_action(session.game, action),
        "state": _serialize_state(session.state),
        "valid_moves": _valid_moves_payload(session.game, session.state, session.current_player),
        "terminated": terminated,
        "winner": winner,
        "current_player": session.current_player,
        "policy": action_probs.tolist(),
        "outcome_value": float(value),
        "message": "Agent move completed.",
    }


@app.route("/api/mcts_stream", methods=["GET"])
def api_mcts_stream():
    """Stream MCTS search progress"""
    session_id = request.args.get("session_id")
    if not session_id:
        abort(400, description="Missing session_id.")

    session = _ensure_session(session_id)
    _ensure_turn(session, session.agent_player)

    # Get number of searches from request or use config default
    try:
        searches = int(request.args.get("searches", BUNDLES[session.bundle_key].mcts_args["num_searches"]))
    except (ValueError, KeyError):
        searches = 600  # Default from your terminal script
    searches = max(1, min(searches, 1000))  # Clamp to reasonable range

    return Response(
        _mcts_stream(session, searches),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.route("/api/session/<session_id>", methods=["DELETE"])
def api_delete_session(session_id: str):
    """Delete a game session"""
    session = SESSIONS.pop(session_id, None)
    if session is None:
        abort(404, description="Session not found.")
    return jsonify({"message": "Session deleted."})


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="AlphaZero Connect Four Web Interface")
    parser.add_argument("--host", default="127.0.0.1", help="Host interface (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=5000, help="Port (default: 5000)")
    parser.add_argument("--debug", action="store_true", help="Run in debug mode")
    args = parser.parse_args()

    print(f"\n{'='*60}")
    print("AlphaZero Connect Four Web Interface")
    print(f"{'='*60}")
    print(f"Starting server at http://{args.host}:{args.port}")
    print("Press Ctrl+C to stop")
    print(f"{'='*60}\n")

    app.run(host=args.host, port=args.port, debug=args.debug)
