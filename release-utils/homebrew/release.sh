#!/bin/bash
set -euo pipefail

# Updates the rclip formula in https://github.com/yurijmikhalevich/homebrew-tap to the version in
# Cargo.toml, whose binaries must already be published in a GitHub release.
# The script requires gh cli and git to be installed and configured,
# and push permissions to the tap.

ORIG_PWD=$(pwd)
VERSION=$(sed -n 's/^version = "\(.*\)"$/\1/p' Cargo.toml | head -n 1)
RELEASE_URL="https://github.com/yurijmikhalevich/rclip/releases/download/v$VERSION"

TMP_DIR=$(mktemp -d -t release-rclip-brew-XXXXXXXXXX)
cd "$TMP_DIR"
echo "Working in $TMP_DIR"

function handle_exit() {
  cd "$ORIG_PWD"
  rm -rf "$TMP_DIR"
  echo "Removed $TMP_DIR"
}
trap handle_exit 0 SIGHUP SIGINT SIGQUIT SIGABRT SIGTERM

# downloaded here because a failed download in the formula's heredoc wouldn't stop the script
for target in aarch64-apple-darwin x86_64-unknown-linux-gnu aarch64-unknown-linux-gnu; do
  curl -fsSL -O "$RELEASE_URL/rclip-$target.tar.gz"
done

function checksum() {
  shasum -a 256 "rclip-$1.tar.gz" | cut -d " " -f 1
}

# The macOS archive is the formula's top-level URL: formulae must have a URL on every platform, Intel Macs
# included, and `on_macos` can't hold one. Linux overrides it.
cat > rclip.rb <<FORMULA
class Rclip < Formula
  desc "Semantic photo search for the command-line"
  homepage "https://github.com/yurijmikhalevich/rclip"
  url "$RELEASE_URL/rclip-aarch64-apple-darwin.tar.gz"
  sha256 "$(checksum aarch64-apple-darwin)"
  license "MIT"

  on_macos do
    depends_on arch: :arm64
  end

  on_linux do
    on_intel do
      url "$RELEASE_URL/rclip-x86_64-unknown-linux-gnu.tar.gz"
      sha256 "$(checksum x86_64-unknown-linux-gnu)"
    end

    on_arm do
      url "$RELEASE_URL/rclip-aarch64-unknown-linux-gnu.tar.gz"
      sha256 "$(checksum aarch64-unknown-linux-gnu)"
    end
  end

  def install
    bin.install "rclip"
    doc.install "LICENSE", "THIRD_PARTY_NOTICES.txt"
  end

  test do
    assert_match "rclip #{version}", shell_output("#{bin}/rclip --version")
  end
end
FORMULA

if [[ "${GITHUB_ACTIONS:-}" ]]; then
  # gh prefers GH_TOKEN over GITHUB_TOKEN, which holds the bot token with access to the tap
  if [[ "${GH_TOKEN:-}" ]]; then
    echo "GH_TOKEN must not be set, gh must use GITHUB_TOKEN"
    exit 1
  fi
  gh auth setup-git
  git clone https://github.com/yurijmikhalevich/homebrew-tap.git homebrew-tap
else
  git clone git@github.com:yurijmikhalevich/homebrew-tap.git homebrew-tap
fi
cd homebrew-tap

PR_BRANCH="release-rclip-$VERSION"
PR_TITLE="rclip $VERSION"

git checkout -b "$PR_BRANCH"
cp ../rclip.rb Formula/rclip.rb
git commit -am "$PR_TITLE"
git push origin "$PR_BRANCH"
PR_URL=$(gh pr create --title "$PR_TITLE" --body "Automated commit updating **rclip** formula to $VERSION" --base main --head "$PR_BRANCH")
# it takes a few seconds for GHA to start checks on the PR
sleep 20
gh pr checks "$PR_BRANCH" --watch --fail-fast
# the tap's publish workflow pulls the PR's bottles into main and closes it; pinning the head commit makes it
# publish only what the checks above tested
RUN_URL=$(gh workflow run publish.yml -f pull_request="${PR_URL##*/}" -f head_sha="$(git rev-parse HEAD)" |
  grep -o 'https://[^ ]*/actions/runs/[0-9]*')
gh run watch "${RUN_URL##*/}" --exit-status

# assert that PR_STATE was closed as it should
PR_STATE=$(gh pr view "$PR_URL" --json state -q .state)
if [ "$PR_STATE" != "CLOSED" ]; then
  echo "PR \"$PR_TITLE\" is not closed"
  exit 1
fi

echo "Released rclip $VERSION"
