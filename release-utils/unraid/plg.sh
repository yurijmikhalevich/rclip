#!/bin/bash
set -euo pipefail

# Prints the Unraid plugin that installs the given release's x86-64 Linux binary.
# Usage: plg.sh <version> <path to rclip-x86_64-unknown-linux-gnu.tar.gz>

version=$1
tarball_sha256=$(sha256sum "$2" | cut -d " " -f 1)
icon_sha256=$(sha256sum resources/icon-512.png | cut -d " " -f 1)
repo=https://github.com/yurijmikhalevich/rclip
# Unraid compares plugin versions as strings, which only orders date-like versions correctly, so the date goes first
plugin_version=$(date -u +%Y.%m.%d.%H%M)-$version
# kept on the flash drive, since Unraid's root filesystem lives in RAM and the plugin reinstalls at every boot
flash=/boot/config/plugins/rclip
app=/usr/local/emhttp/plugins/rclip

cat <<PLG
<?xml version='1.0' standalone='yes'?>
<!DOCTYPE PLUGIN>
<PLUGIN
  name="rclip"
  author="Yurij Mikhalevich"
  version="$plugin_version"
  pluginURL="$repo/releases/latest/download/rclip.plg"
  support="https://forums.unraid.net/topic/201669-plugin-rclip-search-your-photos-by-whats-in-them/"
  project="$repo"
  readme="$repo#readme"
>

<CHANGES>
### $plugin_version
- rclip $version: $repo/releases/tag/v$version
</CHANGES>

<FILE Name="$flash/rclip-$version-x86_64-unknown-linux-gnu.tar.gz">
<URL>$repo/releases/download/v$version/rclip-x86_64-unknown-linux-gnu.tar.gz</URL>
<SHA256>$tarball_sha256</SHA256>
</FILE>

<FILE Name="$flash/rclip.png">
<URL>https://raw.githubusercontent.com/yurijmikhalevich/rclip/v$version/resources/icon-512.png</URL>
<SHA256>$icon_sha256</SHA256>
</FILE>

<FILE Run="/bin/bash">
<INLINE>
<![CDATA[
set -e
rm -rf $app
mkdir -p $app
tar xzf $flash/rclip-$version-x86_64-unknown-linux-gnu.tar.gz --strip-components 1 -C $app
cp $flash/rclip.png $app/rclip.png
echo '**rclip**: grep for images – local, offline image search for the terminal. Run \`rclip --help\` to start.' > $app/README.md
# the model and the indexes go to the array or a pool, where they survive reboots, and not to the flash drive, which
# wears out; rclip.cfg uses Unraid's format for plugin settings, read here, not run
cat > /usr/local/bin/rclip <<'WRAPPER'
#!/bin/bash
# also when edited by hand: without quotes, or with Windows line endings from editing over the flash share
datadir=\$(sed -n 's/^DATADIR=//p' $flash/rclip.cfg 2>/dev/null | tr -d '"\\r')
datadir=\${datadir:-/mnt/user/appdata/rclip}
# the share or pool the data folder is on, such as /mnt/user, is only mounted while the array is started
if ! mountpoint -q "\$(cut -d / -f 1-3 <<< "\$datadir")"; then
  echo "rclip: start the array first; rclip keeps its model and indexes in \$datadir" >&2
  exit 1
fi
RCLIP_DATADIR=\$datadir exec $app/rclip "\$@"
WRAPPER
chmod +x /usr/local/bin/rclip
find $flash -name 'rclip-*.tar.gz' ! -name 'rclip-$version-*' -delete
echo "rclip $version is installed."
echo "By default, it keeps its model and indexes in /mnt/user/appdata/rclip."
echo "To keep them elsewhere, add a line like this to $flash/rclip.cfg:"
echo 'DATADIR="/mnt/cache/rclip"'
echo
]]>
</INLINE>
</FILE>

<FILE Run="/bin/bash" Method="remove">
<INLINE>
<![CDATA[
rm -rf $app /usr/local/bin/rclip $flash
echo "rclip is removed; its model and indexes stay in their folder"
]]>
</INLINE>
</FILE>

</PLUGIN>
PLG
