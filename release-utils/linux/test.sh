#!/bin/bash
set -euo pipefail

# Installs rclip $2 on several distributions from the repositories that release.sh made in $1, with the README's install
# commands. A static server holds a copy of the repositories under the site's name, reachable only from the test
# containers' Docker network. The commands use http, since only the real site has its certificate, and run without sudo
# and prompts, since the containers run as root without a terminal.

REPO=$(realpath "$1")
VERSION=$2
SITE=$(mktemp -d)
NETWORK=rclip-packages-test
trap 'docker rm -f "$NETWORK-site" > /dev/null 2>&1; docker network rm "$NETWORK" > /dev/null 2>&1; rm -rf "$SITE"' EXIT

cp -R "$REPO/." "$SITE"
rm -rf "$SITE/.git"
sed 's|https://|http://|' "$REPO/rpm/yurij-mikhalevich.repo" > "$SITE/rpm/yurij-mikhalevich.repo"

docker network create "$NETWORK" > /dev/null
docker run -d --name "$NETWORK-site" --network "$NETWORK" --network-alias packages.mikhalevi.ch \
  -v "$SITE:/srv:ro" python:3.13-slim python -m http.server 80 --directory /srv > /dev/null
until docker exec "$NETWORK-site" python -c "import urllib.request; urllib.request.urlopen('http://localhost/')" \
  2> /dev/null; do
  sleep 1
done

# the oldest and newest releases of each family the README lists; the Debian and Ubuntu images add curl
for test in buildpack-deps:bullseye-curl,apt buildpack-deps:trixie-curl,apt buildpack-deps:focal-curl,apt \
  buildpack-deps:noble-curl,apt fedora:latest,dnf rockylinux:8,dnf rockylinux:9,dnf opensuse/leap:15.6,zypper \
  opensuse/tumbleweed,zypper; do
  echo "::group::${test%,*}"
  docker run --rm --network "$NETWORK" "${test%,*}" bash -c '
    set -euo pipefail
    # only the repositories under test, so the test needs no mirrors, and the packages need nothing beyond a base system
    rm -f /etc/apt/sources.list /etc/apt/sources.list.d/* /etc/yum.repos.d/* /usr/share/dnf5/repos.d/* \
      /etc/zypp/repos.d/*
    case $1 in
      apt)
        install -d -m 0755 /etc/apt/keyrings
        curl -fsSL http://packages.mikhalevi.ch/signing-key.asc -o /etc/apt/keyrings/yurij-mikhalevich.asc
        echo "deb [signed-by=/etc/apt/keyrings/yurij-mikhalevich.asc] http://packages.mikhalevi.ch/deb stable main" \
          > /etc/apt/sources.list.d/yurij-mikhalevich.list
        apt update && apt install -y rclip
        ;;
      dnf)
        curl -fsSL -o /etc/yum.repos.d/yurij-mikhalevich.repo http://packages.mikhalevi.ch/rpm/yurij-mikhalevich.repo
        dnf install -y rclip
        ;;
      zypper)
        rpm --import http://packages.mikhalevi.ch/signing-key.asc
        zypper addrepo http://packages.mikhalevi.ch/rpm/yurij-mikhalevich.repo
        zypper install -y rclip
        ;;
    esac
    [[ "$(rclip --version)" == "rclip $2" ]]
  ' _ "${test#*,}" "$VERSION"
  echo "::endgroup::"
done
echo "installed rclip $VERSION on every distribution"
