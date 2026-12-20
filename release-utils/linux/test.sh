#!/bin/bash
set -euo pipefail

# Runs the README's install commands on several distributions against the repositories that release.sh made in $1, and
# checks that they install rclip $2. A static server holds a copy of the repositories under the site's name, reachable
# only from the test containers' Docker network, and the commands use http, since only the real site has its
# certificate.

REPO=$(realpath "$1")
VERSION=$2
README=$(realpath README.md)
WORK=$(mktemp -d)
NETWORK=rclip-packages-test
trap 'docker rm -f "$NETWORK-site" > /dev/null 2>&1; docker network rm "$NETWORK" > /dev/null 2>&1; rm -rf "$WORK"' EXIT

cp -R "$REPO" "$WORK/site"
rm -rf "$WORK/site/.git"
mkdir "$WORK/install"
python3 - "$README" "$WORK" << 'EOF'
import re, sys
readme, work = open(sys.argv[1]).read(), sys.argv[2]
def http(text):
  return text.replace('https://packages.mikhalevi.ch', 'http://packages.mikhalevi.ch')
def blocks(heading):
  section = readme.split(f'\n#### {heading}\n', 1)[1].split('\n#### ', 1)[0]
  return re.findall(r'```bash\n(.*?)```', section, re.S)
commands = blocks('Debian and Ubuntu') + blocks('Fedora, RHEL, and openSUSE')
for manager, script in zip(['apt', 'dnf', 'zypper'], commands, strict=True):
  open(f'{work}/install/{manager}.sh', 'w').write(http(script))
repo_file = f'{work}/site/rpm/yurij-mikhalevich.repo'
repo = http(open(repo_file).read())
open(repo_file, 'w').write(repo)
EOF

docker network create "$NETWORK" > /dev/null
docker run -d --name "$NETWORK-site" --network "$NETWORK" --network-alias packages.mikhalevi.ch \
  -v "$WORK/site:/srv:ro" python:3.13-slim python -m http.server 80 --directory /srv > /dev/null
until docker exec "$NETWORK-site" python -c "import urllib.request; urllib.request.urlopen('http://localhost/')" \
  2> /dev/null; do
  sleep 1
done

# the oldest and newest releases of each family the README lists; the Debian and Ubuntu images add the curl the
# commands need
for test in buildpack-deps:bullseye-curl,apt buildpack-deps:trixie-curl,apt buildpack-deps:focal-curl,apt \
  buildpack-deps:noble-curl,apt fedora:latest,dnf rockylinux:8,dnf rockylinux:9,dnf opensuse/leap:15.6,zypper \
  opensuse/tumbleweed,zypper; do
  echo "::group::${test%,*}"
  docker run --rm --network "$NETWORK" -v "$WORK/install:/install:ro" "${test%,*}" bash -c '
    set -euo pipefail
    # only the repositories under test, so the test needs no mirrors, and the packages need nothing beyond a base system
    rm -f /etc/apt/sources.list /etc/apt/sources.list.d/* /etc/yum.repos.d/* /usr/share/dnf5/repos.d/* \
      /etc/zypp/repos.d/*
    # the containers run as root, without sudo
    sudo() { "$@"; }
    export -f sudo
    # answers the package managers prompts with yes, as a user would; dnf and zypper refuse to read answers without a
    # terminal, so they are told to assume yes
    if [[ -f /etc/dnf/dnf.conf ]]; then
      echo assumeyes=True >> /etc/dnf/dnf.conf
    fi
    zypper() { command zypper --non-interactive "$@"; }
    export -f zypper
    bash -e "/install/$1.sh" < <(yes)
    [[ "$(rclip --version)" == "rclip $2" ]]
  ' _ "${test#*,}" "$VERSION"
  echo "::endgroup::"
done
echo "installed rclip $VERSION on every distribution"
