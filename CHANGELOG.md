# ATLAS Pro - Changelog

All notable changes to ATLAS Pro are documented here.

---

## [4.1] - December 2026

### Honest benchmark, fixed environment

#### Fixed

- **Signal control:** the junction's built-in fixed program kept running underneath every controller, so "keep" did not keep. The environment now holds each green until a change is requested, and a change always goes green, yellow, all-red, green.
- **Observation:** every lane of each approach is read (only one of two was). Features use a fixed scale instead of a running normalisation that restarted with every episode.
- **Emergency vehicles:** they were never detected (the code looked for "emergency", the vehicles are called "emergencia" and "ambulancia"). They are detected now, shown to the agent, and holding one is always penalised. Before, a negative weight turned the penalty into a bonus.
- **Throughput and episode length:** throughput counts the whole step, and the step counter no longer survives `reset()`.
- **Baselines:** fixed time, Webster, actuated and max pressure read the real state of the signal instead of keeping their own count, which drifted.
- **Agent:** the value range of the distributional head did not reach the online network; added a plain Double DQN path; the C51 projection is vectorised; checkpoints record their architecture and `DuelingDDQNAgent.from_checkpoint` rebuilds it, so the February models load again.
- **Training:** failed episodes are no longer swallowed. Running out of time is not treated as a terminal state.
- **Docs:** removed result and cost figures with nothing behind them, and the mention of SIL-4 certification. ATLAS is not certified.

#### Added

- `benchmark.py`: comparison measured in mean waiting time per vehicle from SUMO's own trip records, fixed seeds, all methods through the same environment.
- `train.py`: training on all single-junction scenarios with sensor noise and varying demand; the best model is chosen on separate validation seeds.
- `checkpoints_v2/atlas_v2.pt` and `benchmarks/`: the model and raw results behind the README table.
- Tests for the environment (run where SUMO is installed).
- **Several junctions.** The environment controls any number of signals, reads each one's approaches from the network geometry and can show every signal what its neighbours are doing. New networks (`arteria4`, `malla3x3`, `malla2x4`, built by `scripts/make_network_scenarios.py`), `benchmark_network.py` with a green-wave baseline, `train_network.py` and the coordinated model `checkpoints_v2/atlas_red.pt`.
- `atlas/observation.py`: the single definition of what the model is fed. The camera pipeline (`to_observation`), the inference engine and `ntcip_adapter.read_state` now build that same observation, and the engine loads whatever network the checkpoint was trained with.
- The demo dashboards and the demo metrics of `api_produccion.py` say on screen and in every message that their figures are generated, not measured. `certificaciones.py` states that it is a checklist, not a certification.

#### Removed from the repository

- Local tool configuration with an API key, commercial and outreach material, generated image datasets (1.7 GB), a committed virtual environment, runtime logs and debug dumps.

#### Known gaps

- The coordinated model beats the junction-by-junction methods on the networks it was trained on, draws with a green wave on a straight arterial at normal demand and loses to it at peak, and is worse than the simpler methods on a network it never saw.
- The production path (camera, controller adapters, inference engine) has never run against real hardware. It now feeds the model the right observation, but camera wait times and detector queues are estimates.
- The QMIX code (`multi_interseccion.py`) is not benchmarked.
- The scenario `emergencias` contains no emergency vehicles; `simple_emergencias` does.

---

## [4.0] - February 2026

### Current Production Release

This is the current stable release with full QMIX multi-agent coordination and MUSE metacognition.

#### Added

- **QMIX Multi-Agent Coordination:** Value factorization for scalable multi-intersection coordination
- **MUSE Metacognition Engine:** Explainability framework for AI decision auditing
- **ONNX Edge Deployment:** Optimized inference runtime for Jetson hardware
- **Green Wave Optimization:** Automatic corridor synchronization (v4.0.1)
- **Anomaly Detection:** Pattern recognition for incident detection
- **V2I Integration Ready:** Foundation for vehicle-to-infrastructure communication
- **Enhanced Analytics:** Real-time KPI dashboards and reporting
- **Incident Response:** Automatic detection and adaptive control
- **MQTT Support:** Full IoT integration capability
- **Webhook Support:** Event-based integrations for external systems
- **Improved Security:** TLS 1.3, JWT authentication, GDPR compliance

#### Improved

- **Performance:** lower average wait than fixed timing in SUMO simulation (see the benchmark in the README; no field data)

#### Fixed

- Sensor failure graceful degradation
- Controller timeout handling
- NTCIP protocol edge cases
- Memory leaks in long-running deployments

#### Security

- Implemented TLS 1.3 for all connections
- JWT refresh token mechanism
- Input validation and sanitization
- Rate limiting per API client
- Audit logging of all decisions

#### Documentation

- Complete deployment guide
- Architecture documentation
- API reference guide
- Competitive analysis
- Case study templates
- FAQ and troubleshooting

---

## [3.0] - August 2024

### First Production Release

Initial stable release with core Deep RL capabilities.

#### Added

- **Dueling DDQN Algorithm:** Advantage decomposition for stable learning
- **Multi-Intersection Support:** Coordination across adjacent intersections
- **Green Wave Optimization:** Automated corridor synchronization
- **Anomaly Detection:** Pattern recognition for unusual events
- **NTCIP Compatibility:** Standard traffic controller integration
- **REST API:** HTTP endpoints for integration
- **Dashboard:** Web-based visualization
- **Real-time Analytics:** Performance monitoring
- **Alert System:** Incident and performance alerts
- **Historical Reporting:** Exportable analytics

#### Performance

- 25-35% reduction in vehicle wait times
- 10-15% reduction in CO2 emissions
- Support for 100+ intersections per deployment

#### Known Limitations

- Single-city deployment focus
- Limited V2I support
- No MUSE explainability (added in v4.0)
- Cloud dependency for analytics

---

## [2.0] - March 2023

### Beta Release

Second major iteration with expanded capabilities.

#### Added

- **Multi-Intersection Coordination:** NTCIP-based coordination
- **Advanced Sensors:** Support for video detection systems
- **Predictive Analytics:** Early incident detection
- **Configuration UI:** GUI for parameter tuning
- **Mobile Dashboard:** iOS/Android apps
- **Custom Reporting:** Tailored KPI reports

#### Improved

- **Convergence Speed:** Faster learning in new environments
- **Robustness:** Better handling of edge cases

---

## [1.0] - September 2021

### Initial Release

First version with basic Deep RL traffic control.

#### Features

- **Single Intersection Control:** Per-intersection optimization
- **Basic Dueling DQN:** Core RL algorithm
- **Sensor Integration:** Inductive loop support
- **Manual Control:** Operator override capability
- **Basic Logging:** Event and decision logging

#### Limitations

- Single intersection only
- Limited coordination capability
- No cloud integration
- Minimal explainability

---

## Roadmap & Future Releases

### v4.1 (Q2 2026 - May 2026)

**Focus:** V2X Integration & Autonomous Vehicle Support

- [ ] Native V2X (Vehicle-to-Everything) communication
- [ ] AV (autonomous vehicle) awareness and coordination
- [ ] Predictive arrival times for AV
- [ ] Integration with autonomous shuttle pilots
- [ ] Enhanced security for V2X channels

### v4.2 (Q3 2026 - August 2026)

**Focus:** Multi-City Federation & Advanced Analytics

- [ ] City-wide federation architecture
- [ ] Inter-city corridor optimization
- [ ] Cross-city incident coordination
- [ ] Machine learning-based demand prediction
- [ ] Advanced machine learning for weather integration

### v5.0 (Q1 2027 - Target)

**Focus:** Next-Generation AI Architecture

- [ ] Transformer-based models (if beneficial)
- [ ] Federated learning for privacy-preserving updates
- [ ] Quantum-ready architecture design
- [ ] Native multi-modal transportation (cars, buses, bikes)
- [ ] Real-time micro-mobility integration
- [ ] Climate adaptation (heat, rain, snow response)

### v5.1+ (2027+)

**Under Consideration:**

- Automated parking integration
- Pedestrian flow optimization
- Delivery vehicle routing
- Air quality-aware optimization
- Smart grid integration (EV charging)
- Autonomous transit vehicle fleet management

---

## Version Support Matrix

| Version | Released | Status | Support Until | EOL Date |
|---------|----------|--------|---|---|
| 4.0 | Feb 2026 | Current | Feb 2028 | TBD |
| 3.0 | Aug 2024 | Maintenance | Aug 2026 | Aug 2026 |
| 2.0 | Mar 2023 | Legacy | Mar 2024 | Mar 2024 |
| 1.0 | Sep 2021 | EOL | Sep 2022 | Sep 2022 |

**Support Policy:**
- Current version: Full support + new features
- Previous major version (N-1): Bug fixes + security patches only (12 months)
- Older versions: No official support (upgrade recommended)

---

## Upgrade Path

### From v3.x → v4.0

**Upgrade Steps:**
1. Backup current configuration and data (automatic)
2. Download v4.0 release package
3. Review CHANGELOG for breaking changes (none in this case)
4. Run update script (typically 5-10 minutes downtime)
5. Restart edge units and verify

**Automatic Features Enabled Post-Upgrade:**
- MUSE explainability (no configuration needed)
- Enhanced anomaly detection
- Improved green wave coordination
- Performance monitoring enhancements

**Data Compatibility:** Full backward compatibility with v3.x data

### From v2.x → v3.x

**Breaking Changes:**
- Database schema updated (automatic migration)
- API endpoint changes (documented in v3.0 release notes)
- Configuration parameter names updated

**Migration Tool:** Included in v3.0 for automatic conversion

---

## Contributing

For bug reports, feature requests, or contributions:

📧 **Email:** estebanmarcojobs@gmail.com
📞 **Phone:** (Available for enterprise customers)

See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

---

## Versioning Scheme

ATLAS Pro follows Semantic Versioning (MAJOR.MINOR.PATCH):

- **MAJOR:** Significant new features, potential breaking changes
- **MINOR:** New features, backward compatible
- **PATCH:** Bug fixes, security patches, backward compatible

Examples:
- v4.0.0 → v4.0.1: Patch release (bug fix)
- v4.0.2 → v4.1.0: Minor release (new feature)
- v4.1.0 → v5.0.0: Major release (major changes)

---

## Download & Release History

**Current Release:** v4.0.2 (Feb 15, 2026)

**Download:** Contact sales@atlas-ai.tech

**Release History:**
- v4.0.2 - Feb 15, 2026 - Bug fixes + performance improvements
- v4.0.1 - Feb 8, 2026 - Green wave optimization improvements
- v4.0.0 - Feb 1, 2026 - Major release with QMIX + MUSE

---

## Known Issues & Limitations

### v4.0 Known Issues

**Minor Issues:**
- Dashboard WebSocket may disconnect after 24 hours (reconnects automatically)
- MQTT message ordering not guaranteed in high-throughput scenarios
- Jetson Nano may thermal throttle in extreme heat (add cooling)

**Workarounds Provided:** See FAQ or contact support

### Limitations

- **V2I:** Foundation ready but not yet fully integrated (v4.1)
- **Multi-City:** Single autonomous city per deployment (federation in v4.2)
- **Parking:** No parking management integration yet
- **Transit Priority:** Basic support, advanced BRT optimization in v4.1

---

## Acknowledgments

### Contributors & Partners

- NVIDIA (Jetson hardware support)
- MQTT community (message broker integration)
- OpenAI & DeepMind (RL research)
- All municipalities using ATLAS Pro

### Research & References

- Paper: "Deep Reinforcement Learning for Traffic Signal Control" (Ref)
- Paper: "QMIX: Monotonic Value Function Factorisation" (ICML 2020)
- Standards: NTCIP 1202/1203 (NEMA)
- Standards: UTMC (Traffic Management Centre)

---

**Last Updated:** February 15, 2026

For questions about this changelog:
📧 estebanmarcojobs@gmail.com



