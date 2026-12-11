# One immutable robot score row for a shared assignment epoch.
std_msgs/Header header
string robot
uint64 epoch
string registry_version  # canonical port identity convention, not local OPEN-set hash
uint8 state
string committed_port
string[] port_ids
float32[] scores
