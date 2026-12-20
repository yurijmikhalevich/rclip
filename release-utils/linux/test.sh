#!/bin/bash
set -euo pipefail

# Installs rclip with the distribution's package manager from the repositories that release.sh made in /repo, and
# checks that it's the expected version and runs. Run it in each distribution's container, with VERSION set.

# only the repositories under test, so the test doesn't depend on the distributions' mirrors, and the packages'
# dependencies must already be on a base system
rm -f /etc/apt/sources.list /etc/apt/sources.list.d/* /etc/yum.repos.d/* /etc/zypp/repos.d/*

if command -v apt-get > /dev/null; then
  echo "deb [signed-by=/repo/signing-key.asc] file:/repo/deb stable main" > /etc/apt/sources.list.d/rclip.list
  apt-get update -qq
  apt-get install -y -qq rclip > /dev/null
else
  cat > /tmp/rclip.repo <<'REPO'
[rclip]
name=rclip
baseurl=file:///repo/rpm
gpgcheck=1
repo_gpgcheck=1
gpgkey=file:///repo/signing-key.asc
REPO
  if command -v zypper > /dev/null; then
    rpm --import /repo/signing-key.asc
    zypper -q addrepo /tmp/rclip.repo
    zypper -q --non-interactive install rclip > /dev/null
  else
    cp /tmp/rclip.repo /etc/yum.repos.d/
    dnf install -y -q rclip > /dev/null
  fi
fi

[[ "$(rclip --version)" == "rclip $VERSION" ]]
echo "installed rclip $VERSION"
