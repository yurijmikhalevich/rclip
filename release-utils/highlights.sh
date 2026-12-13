#!/usr/bin/env bash
# Prints the highlights of the pull requests merged between two tags, summarized by Copilot, as Markdown for the
# top of the release notes. Needs GH_TOKEN, GH_REPO, COPILOT_GITHUB_TOKEN, and the Copilot CLI.
# usage: release-utils/highlights.sh <previous tag> <tag>
set -euo pipefail

previous_tag=$1
tag=$2

# pull requests are squash-merged into commits whose titles end in (#N); the generate-notes API would list them
# too, but needs a token that can write
titles=$(gh api "repos/$GH_REPO/compare/$previous_tag...$tag" --paginate --jq '.commits[].commit.message | split("\n")[0]')
prs=$(sed -nE 's/.*\(#([0-9]+)\)$/\1/p' <<< "$titles")
# only pull requests marked breaking in their titles, as in feat!:
breaking_prs=$(sed -nE 's/^[a-z]+(\([^)]*\))?!:.*\(#([0-9]+)\)$/\2/p' <<< "$titles" | paste -sd '|' -)
# each pull request's "How does this PR impact the user?" section is already written for users
pulls=$(for pr in $prs; do
  gh pr view "$pr" --json number,title,body --jq '"## #\(.number): \(.title)\n\n" +
    ((.body // "") | capture("## How does this PR impact the user\\?\\s*(?<impact>[\\s\\S]*?)(\\n## |$)").impact // "")'
done)

# with no tools, Copilot can only read the prompt and reply; the prompt goes in -p, as it ignores stdin
# pinned, so the highlights' style doesn't change with Copilot's default model
reply=$(copilot --model claude-sonnet-5.5 -s --no-auto-update --no-custom-instructions --disable-builtin-mcps \
  --no-ask-user --available-tools= \
  -p "$(cat "$(dirname "$0")/../.github/release-highlights-prompt.md")"$'\n\n'"$pulls")

# only the bullets, in case Copilot adds anything around them; a bullet is breaking if it cites a breaking pull request
bullets=$(grep '^- ' <<< "$reply" || true)
breaking=$([[ -z $breaking_prs ]] || grep -E "#($breaking_prs)\b" <<< "$bullets" || true)
other=$(if [[ -z $breaking_prs ]]; then echo "$bullets"; else grep -vE "#($breaking_prs)\b" <<< "$bullets" || true; fi)
[[ -n $breaking$other ]] || exit 0

echo "## Highlights since [$previous_tag](https://github.com/$GH_REPO/releases/tag/$previous_tag)"
if [[ -n $breaking ]]; then
  printf '\n### Breaking changes\n\n%s\n' "$breaking"
  [[ -z $other ]] || printf '\n### Other highlights\n\n%s\n' "$other"
else
  printf '\n%s\n' "$other"
fi
