#!/bin/sh
# Build path for the iPhone and install it. Signing settings come from the environment or from iOS/local.env
# (not committed), for example:
#   DEVELOPMENT_TEAM=ABCDE12345            # your Apple development team ID
#   BUNDLE_ID=com.yourdomain.path          # a bundle ID your team can register
#   DEVICE=00000000-0000000000000000       # the phone's UDID (xcrun devicectl list devices)
set -eu
cd "$(dirname "$0")"
[ -f local.env ] && . ./local.env
: "${DEVELOPMENT_TEAM:?set DEVELOPMENT_TEAM in iOS/local.env}" "${DEVICE:?set DEVICE in iOS/local.env}"
BUNDLE_ID="${BUNDLE_ID:-com.example.path}"
xcodegen generate --quiet
xcodebuild -project path.xcodeproj -scheme path -configuration Release -destination "id=$DEVICE" \
  -allowProvisioningUpdates -allowProvisioningDeviceRegistration -derivedDataPath build \
  DEVELOPMENT_TEAM="$DEVELOPMENT_TEAM" PRODUCT_BUNDLE_IDENTIFIER="$BUNDLE_ID" \
  CURRENT_PROJECT_VERSION="$(date +%s)" build | grep -E "error:|warning: .*path/|BUILD (SUCCEEDED|FAILED)"
xcrun devicectl device install app --device "$DEVICE" build/Build/Products/Release-iphoneos/path.app
