#!/usr/bin/env bash
# Build only. This script never installs or loads a kernel module.
set -euo pipefail
CAN_DRIVER_SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
CAN_DRIVER_REPO="$(cd "$CAN_DRIVER_SCRIPT_DIR/../.." && pwd)"
CAN_DRIVER_KERNEL="$(uname -r)"
if [[ "$CAN_DRIVER_KERNEL" != "5.15.0-102-generic" ]]; then
  echo "This reviewed backport targets 5.15.0-102-generic." >&2
  exit 1
fi
CAN_DRIVER_BUILD="${1:-$CAN_DRIVER_REPO/tmp/gs_usb_eai-$CAN_DRIVER_KERNEL}"
mkdir -p "$CAN_DRIVER_BUILD"
CAN_DRIVER_BUILD="$(cd "$CAN_DRIVER_BUILD" && pwd)"
export TMPDIR="$CAN_DRIVER_BUILD"
curl --fail --location --proto '=https' \
  https://raw.githubusercontent.com/gregkh/linux/v5.15.209/drivers/net/can/usb/gs_usb.c \
  --output "$CAN_DRIVER_BUILD/upstream.c"
printf '%s  %s\n' a547c24dc62c7c599b33a8846e31bb11cf583eaab66bf112c44e3fff55df537e "$CAN_DRIVER_BUILD/upstream.c" | sha256sum --check -
cp "$CAN_DRIVER_BUILD/upstream.c" "$CAN_DRIVER_BUILD/gs_usb_eai.c"
patch --batch --directory="$CAN_DRIVER_BUILD" --input="$CAN_DRIVER_SCRIPT_DIR/follower-only.patch"
printf '%s  %s\n' a3856958f9ac40f17466f01f481b2b1c5f5683aa6200b82902bc4474d73f46b3 "$CAN_DRIVER_BUILD/gs_usb_eai.c" | sha256sum --check -
printf 'obj-m += gs_usb_eai.o\n' > "$CAN_DRIVER_BUILD/Makefile"
make -C "/lib/modules/$CAN_DRIVER_KERNEL/build" M="$CAN_DRIVER_BUILD" modules -j2
test "$(modinfo -F name "$CAN_DRIVER_BUILD/gs_usb_eai.ko")" = gs_usb_eai
echo "Built $CAN_DRIVER_BUILD/gs_usb_eai.ko; not installed or loaded."
modinfo -F vermagic "$CAN_DRIVER_BUILD/gs_usb_eai.ko"
sha256sum "$CAN_DRIVER_BUILD/gs_usb_eai.ko"
