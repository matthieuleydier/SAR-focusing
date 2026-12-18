#!/usr/bin/env bash
# Fetch one Sentinel-1 Stripmap (SM) Level-0 product from Copernicus Data Space.
# Needs: curl, jq, and a free CDSE account (https://dataspace.copernicus.eu).
# Usage: CDSE_USER=you@example.com CDSE_PASS='...' ./fetch_s1_sm_l0.sh
set -euo pipefail
mkdir -p data && cd data

# 1) Search (no login needed): newest SM RAW products (beams S1..S6, names like S1A_S3_RAW__0SDV_...)
FILTER="Collection/Name eq 'SENTINEL-1' and contains(Name,'_RAW__0S') and (startswith(Name,'S1A_S') or startswith(Name,'S1C_S')) and ContentDate/Start gt 2025-01-01T00:00:00.000Z"
curl -sG "https://catalogue.dataspace.copernicus.eu/odata/v1/Products" \
  --data-urlencode "\$filter=$FILTER" --data-urlencode '$orderby=ContentDate/Start desc' \
  --data-urlencode '$top=5' > search.json
jq -r '.value[] | "\(.Id)  \(.Name)  \((.ContentLength/1e6|floor))MB  online=\(.Online)"' search.json
ID=$(jq -r '.value[0].Id' search.json); NAME=$(jq -r '.value[0].Name' search.json)
echo "Picking: $NAME"

# 2) Get an access token (valid ~10 min)
TOKEN=$(curl -s -d client_id=cdse-public -d grant_type=password \
  --data-urlencode "username=$CDSE_USER" --data-urlencode "password=$CDSE_PASS" \
  https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token | jq -r .access_token)

# 3) Download the zipped .SAFE and unzip it
curl -L --fail -H "Authorization: Bearer $TOKEN" -o "${NAME%.SAFE}.zip" \
  "https://download.dataspace.copernicus.eu/odata/v1/Products($ID)/\$value"
unzip -q "${NAME%.SAFE}.zip" && ls -lh "$NAME"
