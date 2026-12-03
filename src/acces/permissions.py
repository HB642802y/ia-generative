
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[2]

CONFIG = ROOT / "config" / "utilisateurs.yaml"


def get_user_groups(username):

    with CONFIG.open(encoding="utf-8") as f:
        config = yaml.safe_load(f)

    users = config["users"]

    if username not in users:
        raise PermissionError("Utilisateur inconnu")

    groups = users[username].get("groups", [])

    if not groups:
        raise PermissionError("Aucun groupe autorise")

    return groups
