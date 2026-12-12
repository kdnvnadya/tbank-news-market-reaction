#!/bin/bash
# Use a verified root for this invocation only. No Keychain changes.
set -eu
cd "$(dirname "$0")/.."
# Use system trust first. Retry certificate errors only with the pinned root.
if python3 -m tbank_news.csv_history; then
    exit 0
else
    code=$?
    case "$code" in
        60|77) ;;
        *) exit "$code" ;;
    esac
fi
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
# Russian Trusted Root CA, valid until 2032-02-27.
# https://www.gosuslugi.ru/crt  https://pasw.ru/en/russian-trusted-ca/
expected=d26d2d0231b7c39f92cc738512ba54103519e4405d68b5bd703e9788ca8ecf31
check_root() {
    openssl x509 -in "$1" -outform DER -out "$work/root.der" 2>/dev/null || return 1
    actual=$(shasum -a 256 "$work/root.der" | cut -d ' ' -f1)
    [ "$actual" = "$expected" ] || return 1
    # Re-encode just the pinned certificate, excluding any additional PEM blocks.
    openssl x509 -inform DER -in "$work/root.der" -out "$work/root.pem"
}
# The server may already supply the root. Only the pinned DER is accepted.
openssl s_client -connect iss.moex.com:443 -servername iss.moex.com -showcerts </dev/null 2>/dev/null |
    awk -v dir="$work" '/^-----BEGIN CERTIFICATE-----/{n++; file=dir "/cert" n}
        file {print > file} /^-----END CERTIFICATE-----/{close(file); file=""}'
for cert in "$work"/cert*; do
    if check_root "$cert"; then break; fi
done
if [ ! -s "$work/root.pem" ]; then
    curl -fsS --max-time 25 https://gu-st.ru/content/lending/russian_trusted_root_ca_pem.crt -o "$work/download.crt"
    check_root "$work/download.crt" || { echo "Не удалось подтвердить отпечаток Russian Trusted Root CA." >&2; exit 1; }
fi
echo "Отпечаток Russian Trusted Root CA проверен. Загружаю TCSG и IMOEX…"
CURL_CA_BUNDLE="$work/root.pem" python3 -m tbank_news.csv_history
