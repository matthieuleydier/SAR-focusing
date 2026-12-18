#!/usr/bin/env bash
# Fetch one Sentinel-1 Stripmap (SM) Level-0 product from Copernicus Data Space (CDSE).
# Needs: curl, jq, unzip, and a free CDSE account (https://dataspace.copernicus.eu).
#
# Usage (from anywhere):
#   export CDSE_USER='you@example.com'
#   read -rs CDSE_PASS && export CDSE_PASS        # type your password, it is not echoed
#   bash scripts/fetch_s1_sm_l0.sh                 # newest SM product
#   bash scripts/fetch_s1_sm_l0.sh <product-id>    # or a specific Id from the list
# If your CDSE account has two-factor authentication, also: export CDSE_TOTP=123456
set -euo pipefail

: "${CDSE_USER:?set CDSE_USER to your CDSE login e-mail}"
: "${CDSE_PASS:?set CDSE_PASS to your CDSE password}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$REPO_ROOT/data" && cd "$REPO_ROOT/data"

# 1) Search (no login needed): newest SM RAW products (beams S1..S6, names like S1C_S3_RAW__0SDV_...)
FILTER="Collection/Name eq 'SENTINEL-1' and contains(Name,'_RAW__0S') and (startswith(Name,'S1A_S') or startswith(Name,'S1C_S')) and ContentDate/Start gt 2025-01-01T00:00:00.000Z"
curl -sSfG "https://catalogue.dataspace.copernicus.eu/odata/v1/Products" \
  --data-urlencode "\$filter=$FILTER" --data-urlencode '$orderby=ContentDate/Start desc' \
  --data-urlencode '$top=5' > search.json
jq -r '.value[] | "\(.Id)  \(.Name)  \((.ContentLength/1e6|floor))MB  online=\(.Online)"' search.json

ID="${1:-$(jq -r '.value[0].Id' search.json)}"
NAME=$(curl -sSf "https://catalogue.dataspace.copernicus.eu/odata/v1/Products($ID)" | jq -r .Name)
echo "Picking: $NAME"

# 2) Get an access token (valid ~10 min). Fail loudly instead of sending "Bearer null".
TOKEN_ARGS=(-d client_id=cdse-public -d grant_type=password
            --data-urlencode "username=$CDSE_USER" --data-urlencode "password=$CDSE_PASS")
[[ -n "${CDSE_TOTP:-}" ]] && TOKEN_ARGS+=(-d "totp=$CDSE_TOTP")
TOKEN_JSON=$(curl -sS "${TOKEN_ARGS[@]}" \
  https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token)
TOKEN=$(jq -r '.access_token // empty' <<<"$TOKEN_JSON")
if [[ -z "$TOKEN" ]]; then
  echo "Could not get a CDSE access token: $(jq -r '.error_description // .error // .' <<<"$TOKEN_JSON")" >&2
  echo "Check CDSE_USER / CDSE_PASS (log in once at https://dataspace.copernicus.eu to be sure)." >&2
  exit 1
fi
echo "Got an access token."

# 3) Download the zipped .SAFE and unzip it.
#    The download service answers with a redirect to another host; plain `curl -L`
#    drops the Authorization header on that hop (-> 401), so use --location-trusted.
ZIP="${NAME%.SAFE}.zip"
curl --fail --location-trusted -H "Authorization: Bearer $TOKEN" -o "$ZIP" \
  "https://download.dataspace.copernicus.eu/odata/v1/Products($ID)/\$value"
unzip -q -o "$ZIP" && ls -lh "$NAME"
