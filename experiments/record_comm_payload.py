#!/usr/bin/env python3
"""Measure serialized inter-robot ROS application payload.

COMM_SPECS is a semicolon-separated list of:
  topic|delivery_multiplier|category

The subscriber records the serialized message length once.  ``logical_bytes``
multiplies that length by the number of remote consumers in the declared
architecture.  Counting begins only when MISSION_FILE appears.
"""

import csv
import os
import threading
import time

import rospy
from rospy.msg import AnyMsg


OUT = os.environ.get("COMM_OUT", "/tmp/comm_payload.csv")
SUMMARY_OUT = os.environ.get(
    "COMM_SUMMARY_OUT", os.path.splitext(OUT)[0] + "_summary.csv")
MISSION_FILE = os.environ.get(
    "MISSION_FILE", "/tmp/mission_assignment.csv")
SPEC_TEXT = os.environ.get("COMM_SPECS", "")


def parse_specs(text):
    specs = []
    for raw in text.split(";"):
        raw = raw.strip()
        if not raw:
            continue
        parts = raw.split("|")
        if len(parts) != 3:
            raise ValueError("bad COMM_SPECS item: {!r}".format(raw))
        topic, multiplier, category = parts
        specs.append((topic.strip(), int(multiplier), category.strip()))
    return specs


class TopicStat:
    def __init__(self, topic, multiplier, category):
        self.topic = topic
        self.multiplier = multiplier
        self.category = category
        self.messages = 0
        self.serialized_bytes = 0
        self.max_size = 0


class CommunicationRecorder:
    def __init__(self):
        self.lock = threading.Lock()
        self.stats = {
            topic: TopicStat(topic, multiplier, category)
            for topic, multiplier, category in parse_specs(SPEC_TEXT)}
        self.active = False
        self.t0_sim = None
        self.t0_wall = None
        self.subscribers = [
            rospy.Subscriber(
                topic, AnyMsg, self._callback, callback_args=topic,
                queue_size=100)
            for topic in self.stats]
        rospy.Timer(rospy.Duration(0.2), self._poll_start)
        rospy.Timer(rospy.Duration(1.0), self._dump)
        rospy.on_shutdown(self._dump)
        rospy.loginfo(
            "[comm-recorder] topics=%d waiting for %s",
            len(self.stats), MISSION_FILE)

    def _poll_start(self, _event):
        if self.active or not os.path.isfile(MISSION_FILE):
            return
        self.t0_sim = rospy.Time.now().to_sec()
        self.t0_wall = time.monotonic()
        self.active = True
        rospy.loginfo("[comm-recorder] measurement started")

    def _callback(self, msg, topic):
        if not self.active:
            return
        size = len(msg._buff)
        with self.lock:
            stat = self.stats[topic]
            stat.messages += 1
            stat.serialized_bytes += size
            stat.max_size = max(stat.max_size, size)

    def _durations(self):
        if not self.active:
            return 0.0, 0.0
        return (
            max(0.0, rospy.Time.now().to_sec() - self.t0_sim),
            max(0.0, time.monotonic() - self.t0_wall))

    @staticmethod
    def _ensure_parent(path):
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)

    def _dump(self, _event=None):
        sim_s, wall_s = self._durations()
        with self.lock:
            rows = [
                (
                    stat.topic, stat.category, stat.multiplier,
                    stat.messages, stat.serialized_bytes,
                    stat.serialized_bytes * stat.multiplier,
                    (float(stat.serialized_bytes) / stat.messages
                     if stat.messages else 0.0),
                    stat.max_size)
                for stat in self.stats.values()]
        self._ensure_parent(OUT)
        with open(OUT, "w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow([
                "topic", "category", "delivery_multiplier",
                "message_count", "serialized_bytes", "logical_bytes",
                "mean_message_bytes", "max_message_bytes",
                "duration_sim_s", "duration_wall_s",
                "logical_Bps_sim", "logical_Bps_wall"])
            for row in rows:
                logical = row[5]
                writer.writerow(list(row) + [
                    "{:.3f}".format(sim_s), "{:.3f}".format(wall_s),
                    "{:.3f}".format(logical / sim_s if sim_s > 0 else 0.0),
                    "{:.3f}".format(logical / wall_s if wall_s > 0 else 0.0)])

        totals = {}
        for row in rows:
            category = row[1]
            item = totals.setdefault(category, [0, 0, 0])
            item[0] += row[3]
            item[1] += row[4]
            item[2] += row[5]
        all_messages = sum(row[3] for row in rows)
        all_serialized = sum(row[4] for row in rows)
        all_logical = sum(row[5] for row in rows)
        totals["TOTAL"] = [all_messages, all_serialized, all_logical]
        self._ensure_parent(SUMMARY_OUT)
        with open(SUMMARY_OUT, "w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow([
                "category", "message_count", "serialized_bytes",
                "logical_bytes", "duration_sim_s", "duration_wall_s",
                "logical_Bps_sim", "logical_Bps_wall"])
            for category in sorted(totals, key=lambda key: key != "TOTAL"):
                messages, serialized, logical = totals[category]
                writer.writerow([
                    category, messages, serialized, logical,
                    "{:.3f}".format(sim_s), "{:.3f}".format(wall_s),
                    "{:.3f}".format(
                        logical / sim_s if sim_s > 0 else 0.0),
                    "{:.3f}".format(
                        logical / wall_s if wall_s > 0 else 0.0)])


def main():
    rospy.init_node("communication_payload_recorder", anonymous=True)
    CommunicationRecorder()
    rospy.spin()


if __name__ == "__main__":
    main()
