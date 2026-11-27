#!/bin/bash
if [ -z "$1" ]; then
echo "Usage: gitsave "commit message" [files or directories to add]"
exit 1
fi
commit_message="$1"
shift
echo "Pulling latest changes..."
if ! git pull --rebase --autostash; then
echo "Error: Failed to pull latest changes."
exit 1
fi
if [ "$#" -eq 0 ]; then
echo "No files specified. Adding all uncommitted changes."
git add -A
else
echo "Adding specified files: $@"
git add -A "$@"
fi
echo "Committing changes with message: "$commit_message""
if ! git commit -m "$commit_message"; then
echo "Error: Failed to commit changes."
exit 1
fi
echo "Pushing changes..."
if ! git push; then
echo "Error: Failed to push changes."
exit 1
fi
echo "Changes saved and pushed successfully!"
