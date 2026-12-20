#!/bin/bash
set -euo pipefail

# Adds the .deb and .rpm packages of the release's Linux binaries to the apt and dnf repositories in the checkout of
# https://github.com/yurijmikhalevich/packages at $1, keeping the newest few versions, and signs them. It also writes
# the signing key and the dnf and zypper repository file that the README's install commands download.
# Needs the release's rclip-*-unknown-linux-gnu.tar.gz in the current directory, nfpm, apt-ftparchive, createrepo_c,
# and the signing key in PACKAGES_GPG_PRIVATE_KEY and PACKAGES_GPG_PASSPHRASE.

REPO=$(realpath "$1")
VERSION=$(sed -n 's/^version = "\(.*\)"$/\1/p' Cargo.toml | head -n 1)
KEEP=3
CONFIG=$(realpath release-utils/linux/nfpm.yaml)

export GNUPGHOME KEY_FILE VERSION ARCH
GNUPGHOME=$(mktemp -d)
KEY_FILE="$GNUPGHOME/key.asc"
trap 'rm -rf "$GNUPGHOME"' EXIT
printenv PACKAGES_GPG_PRIVATE_KEY > "$KEY_FILE"
gpg --batch --import "$KEY_FILE"
export NFPM_RPM_PASSPHRASE="$PACKAGES_GPG_PASSPHRASE"
function sign() {
  gpg --batch --yes --pinentry-mode loopback --passphrase-fd 3 "$@" 3<<< "$PACKAGES_GPG_PASSPHRASE"
}

gpg --armor --export > "$REPO/signing-key.asc"
mkdir -p "$REPO/deb/pool/main/r/rclip" "$REPO/rpm"
cat > "$REPO/rpm/yurij-mikhalevich.repo" << 'EOF'
[yurij-mikhalevich]
name=Yurij Mikhalevich's packages
baseurl=https://packages.mikhalevi.ch/rpm
enabled=1
gpgcheck=1
repo_gpgcheck=1
gpgkey=https://packages.mikhalevi.ch/signing-key.asc
EOF
for ARCH in amd64 arm64; do
  target=$([[ "$ARCH" == amd64 ]] && echo x86_64 || echo aarch64)-unknown-linux-gnu
  tar xzf "rclip-$target.tar.gz"
  (
    cd "rclip-$target"
    nfpm package --config "$CONFIG" --packager deb --target "$REPO/deb/pool/main/r/rclip/"
    nfpm package --config "$CONFIG" --packager rpm --target "$REPO/rpm/"
  )
done

# version-sorted, so 5.10.0 is newer than 5.9.0
for pattern in "deb/pool/main/r/rclip/rclip_*_amd64.deb" "deb/pool/main/r/rclip/rclip_*_arm64.deb" \
  "rpm/rclip-*.x86_64.rpm" "rpm/rclip-*.aarch64.rpm"; do
  # shellcheck disable=SC2086
  printf '%s\n' $REPO/$pattern | sort -V | head -n -"$KEEP" | xargs -r rm
done

cd "$REPO/deb"
for arch in amd64 arm64; do
  mkdir -p "dists/stable/main/binary-$arch"
  apt-ftparchive --arch "$arch" packages pool > "dists/stable/main/binary-$arch/Packages"
  gzip -9kf "dists/stable/main/binary-$arch/Packages"
done
apt-ftparchive -o APT::FTPArchive::Release::Origin="Yurij Mikhalevich" \
  -o APT::FTPArchive::Release::Label="Yurij Mikhalevich" -o APT::FTPArchive::Release::Suite=stable \
  -o APT::FTPArchive::Release::Codename=stable -o APT::FTPArchive::Release::Architectures="amd64 arm64" \
  -o APT::FTPArchive::Release::Components=main release dists/stable > Release
mv Release dists/stable/Release
sign --clearsign --output dists/stable/InRelease dists/stable/Release
sign --armor --detach-sign --output dists/stable/Release.gpg dists/stable/Release

cd "$REPO/rpm"
rm -rf repodata
createrepo_c .
sign --armor --detach-sign --output repodata/repomd.xml.asc repodata/repomd.xml

echo "Added rclip $VERSION to $REPO"
