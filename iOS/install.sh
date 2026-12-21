#!/bin/sh
# Build path for the iPhone and install it. DEVICE defaults to Geoffrey's iPhone "noether".
set -eu
cd "$(dirname "$0")"
DEVICE="${DEVICE:-00000000-0000000000000000}"
xcodegen generate --quiet
xcodebuild -project path.xcodeproj -scheme path -configuration Release -destination "id=$DEVICE" \
  -allowProvisioningUpdates -allowProvisioningDeviceRegistration -derivedDataPath build \
  CURRENT_PROJECT_VERSION="$(date +%s)" build | grep -E "error:|warning: .*path/|BUILD (SUCCEEDED|FAILED)"
xcrun devicectl device install app --device "$DEVICE" build/Build/Products/Release-iphoneos/path.app
