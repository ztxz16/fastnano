#!/usr/bin/env bash
# Run against a local fastnano service with the default name and effort.
set -eu
url=$1
check() {
    local endpoint=$1 field=$2 payload=$3 response
    response=$(curl -fsS -H 'Content-Type: application/json' --data "$payload" \
        "$url/$endpoint")
    # Tekken v15, low effort, one assistant turn and two parallel calls.
    if [[ $response != *"\"$field\":46,"* ]]; then
        echo "unexpected template length on $endpoint" >&2
        exit 1
    fi
}

chat='{"model":"fastnano","temperature":0,"max_tokens":7,"messages":[
  {"role":"user","content":"Find weather"},
  {"role":"assistant","content":null,"tool_calls":[
    {"type":"function","id":"000000000","function":{"name":"x0","arguments":"{\"a\":1}"}},
    {"type":"function","id":"000000001","function":{"name":"x1","arguments":"{\"a\":1}"}}]},
  {"role":"tool","tool_call_id":"000000001","content":"ok1"},
  {"role":"tool","tool_call_id":"000000000","content":"ok0"}]}'
check chat/completions prompt_tokens "$chat"
check responses input_tokens '{"model":"fastnano","temperature":0,"max_output_tokens":7,"input":[
  {"role":"user","content":"Find weather"},
  {"type":"reasoning","summary":[]},
  {"type":"function_call","name":"x0","call_id":"000000000","arguments":{"a":1}},
  {"type":"function_call","name":"x1","call_id":"000000001","arguments":{"a":1}},
  {"type":"function_call_output","call_id":"000000000","output":"ok0"},
  {"type":"function_call_output","call_id":"000000001","output":"ok1"}]}'
duplicate=$(printf '%s' "$chat" | sed 's/000000001/000000000/g')
status=$(curl -sS -o /dev/null -w '%{http_code}' -H 'Content-Type: application/json' \
    --data "$duplicate" "$url/chat/completions")
[[ $status == 400 ]]
echo "PASS parallel tool histories"
