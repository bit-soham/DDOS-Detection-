# extract_features.zeek
# Extracts ML features for DDoS detection (Fixed Type Safety)

@load base/protocols/conn

redef detect_filtered_trace = F;

module DDoS;

export {
    redef enum Log::ID += { LOG };

    type Info: record {
        ts: time        &log;
        uid: string     &log;
        id: conn_id     &log;
        # FIX: Changed 'string' to 'transport_proto' to match Zeek's data type
        proto: transport_proto   &log; 
        
        # Added &optional to prevent crashes on empty connections
        duration: interval &log &optional;
        orig_bytes: count &log &optional;
        resp_bytes: count &log &optional;
        orig_pkts: count  &log &optional;
        resp_pkts: count  &log &optional;
        
        byte_ratio: double &log;
        pkt_ratio: double &log;
    };
}

event zeek_init() {
    Log::create_stream(DDoS::LOG, [$columns=Info, $path="ddos_features"]);
}

event connection_state_remove(c: connection) {
    # Safely get values, defaulting to 0 if missing
    local ob = (c$conn?$orig_bytes) ? c$conn$orig_bytes : 0;
    local rb = (c$conn?$resp_bytes) ? c$conn$resp_bytes : 0;
    local op = (c$conn?$orig_pkts) ? c$conn$orig_pkts : 0;
    local rp = (c$conn?$resp_pkts) ? c$conn$resp_pkts : 0;
    
    # Avoid division by zero
    local b_ratio = (rb > 0) ? (ob + 0.0) / rb : 0.0;
    local p_ratio = (rp > 0) ? (op + 0.0) / rp : 0.0;

    local rec: Info = [
        $ts=c$start_time,
        $uid=c$uid,
        $id=c$id,
        $proto=get_port_transport_proto(c$id$resp_p),
        $duration=(c?$duration ? c$duration : 0secs), # Handle missing duration
        $orig_bytes=ob,
        $resp_bytes=rb,
        $orig_pkts=op,
        $resp_pkts=rp,
        $byte_ratio=b_ratio,
        $pkt_ratio=p_ratio
    ];

    Log::write(DDoS::LOG, rec);
}