# Versioned, compressed transport for local skeletons and merged global graphs.
# The payload is produced by coop_nav2.compact_codec.  Visualization messages
# remain separate and are not part of the inter-robot data path.

uint8 LOCAL_SKELETON=1
uint8 GLOBAL_GRAPH=2

std_msgs/Header header
uint8 payload_type
uint32 revision
uint32 uncompressed_size
uint32 crc32
uint8[] data
