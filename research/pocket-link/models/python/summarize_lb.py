import json
d = json.load(open('lb_run1.json'))

print('=== FREQUENCY x POWER @ 1000 km ===')
print('bw_MHz f_MHz tx_W eirp fspl rx_dBm noise SNR_dB cap_Mbps util delay_ms meets_cap all_met reqTx_W')
best = None
for r in d['frequency_power_sweep_1000km']:
    print(r['bandwidth_hz']/1e6, r['frequency_mhz'], r['tx_power_w'],
          r['eirp_dbm'], r['fspl_db'], r['rx_power_dbm'], r['noise_dbm'],
          r['snr_db'], r['capacity_mbps'], r['capacity_utilization'],
          r['prop_delay_ms'], r['meets_capacity'], r['all_targets_met'],
          r['required_tx_power_for_500m_w'])
    if r['meets_capacity']:
        best = r

print()
print('Any config meeting 500 Mbps at 1000 km?', best is not None)

print()
print('=== NEAR-FIELD MAGNETIC (LRA coil N=100 R=6mm I=200mA) ===')
print('dist_km    B_uT            att_dB_vs_1uT   detectable')
for r in d['near_field_magnetic_decay']:
    print(r['distance_km'], r['b_ut'], r['attenuation_db_vs_1ut'], r['detectable_above_1ut'])
