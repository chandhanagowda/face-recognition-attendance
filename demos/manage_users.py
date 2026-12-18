"""List or delete registered users.

Run:  python -m demos.manage_users list
      python -m demos.manage_users delete 3

Deleting a user removes their embeddings too (the right to have biometric data erased).
"""
from __future__ import annotations

import argparse
import sys

from app.database import repository
from app.database.database import Database
from demos import run_demo


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list")
    delete = sub.add_parser("delete")
    delete.add_argument("user_id", type=int)
    args = parser.parse_args()

    db = Database()
    with db.session() as session:
        if args.command == "list":
            users = repository.list_users(session)
            if not users:
                print("No users registered.")
            for u in users:
                print(f"{u.id:>4}  {u.employee_id:<12} {u.name:<25} {u.email:<30} "
                      f"{len(u.samples)} samples  {u.embedding_model}  {u.created_at:%Y-%m-%d}")
            return 0
        if repository.delete_user(session, args.user_id):
            print(f"Deleted user {args.user_id} and their face embeddings.")
            return 0
        print(f"No user with id {args.user_id}.")
        return 1


if __name__ == "__main__":
    sys.exit(run_demo(main))
