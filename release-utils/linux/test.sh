#!/bin/bash
set -euo pipefail

# Installs rclip $2 on several distributions from the repositories that release.sh made in $1, with each distribution's
# package manager, and checks the installed version. The nightly test-latest-stable-release workflow installs from the
# published site with the README's commands.

REPO=$(realpath "$1")
VERSION=$2

# the oldest and newest releases of each family the README lists
for image in debian:11 debian:13 ubuntu:20.04 ubuntu:24.04 fedora:latest rockylinux:8 rockylinux:9 opensuse/leap:15.6 \
  opensuse/tumbleweed; do
  echo "::group::$image"
  docker run --rm -v "$REPO:/repo:ro" "$image" bash -c '
    set -euo pipefail
    # only the repositories under test, so the test needs no mirrors, and the packages need nothing beyond a base system
    rm -f /etc/apt/sources.list /etc/apt/sources.list.d/* /etc/yum.repos.d/* /usr/share/dnf5/repos.d/* \
      /etc/zypp/repos.d/*
    sed "s|https://packages.mikhalevi.ch|file:///repo|" /repo/rpm/yurij-mikhalevich.repo > /tmp/rclip.repo
    if command -v apt-get > /dev/null; then
      echo "deb [signed-by=/repo/signing-key.asc] file:/repo/deb stable main" > /etc/apt/sources.list.d/rclip.list
      apt-get update
      apt-get install -y rclip
    elif command -v zypper > /dev/null; then
      rpm --import /repo/signing-key.asc
      zypper addrepo /tmp/rclip.repo
      zypper --non-interactive install rclip
    else
      cp /tmp/rclip.repo /etc/yum.repos.d/
      dnf install -y rclip
    fi
    [[ "$(rclip --version)" == "rclip $1" ]]
    # the notices that must accompany the binary
    { dpkg -L rclip 2> /dev/null || rpm -ql rclip; } | grep -Fx /usr/share/doc/rclip/THIRD_PARTY_NOTICES.txt
  ' _ "$VERSION"
  echo "::endgroup::"
done
echo "installed rclip $VERSION on every distribution"
