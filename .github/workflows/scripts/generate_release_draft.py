#!/usr/bin/env python
# coding: utf-8

import argparse
import os
import re

import requests

COMMIT_API = "https://api.github.com/repos/hpcaitech/ColossalAI/commits"
TAGS_API = "https://api.github.com/repos/hpcaitech/ColossalAI/tags"
LATEST_RELEASE_API = "https://api.github.com/repos/hpcaitech/ColossalAI/releases/latest"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, help="output path for the release draft", required=True)
    parser.add_argument("--version", type=str, help="current version to release", required=True)
    return parser.parse_args()


def get_latest_tag_commit(current_version, headers=None):
    latest_resp = requests.get(url=LATEST_RELEASE_API, headers=headers, timeout=30)
    if latest_resp.ok:
        tag_name = latest_resp.json().get("tag_name")
        if tag_name and tag_name != current_version:
            ref_resp = requests.get(
                url=f"https://api.github.com/repos/hpcaitech/ColossalAI/git/ref/tags/{tag_name}",
                headers=headers,
                timeout=30,
            )
            if ref_resp.ok:
                obj = ref_resp.json().get("object", {})
                sha = obj.get("sha")
                if obj.get("type") == "tag" and sha:
                    tag_resp = requests.get(
                        url=f"https://api.github.com/repos/hpcaitech/ColossalAI/git/tags/{sha}",
                        headers=headers,
                        timeout=30,
                    )
                    tag_resp.raise_for_status()
                    sha = tag_resp.json()["object"]["sha"]
                if sha:
                    return sha, tag_name

    res = requests.get(url=f"{TAGS_API}?per_page=100", headers=headers, timeout=30)
    res.raise_for_status()
    for tag in res.json():
        name = tag["name"]
        if name == current_version or name.startswith("archive/"):
            continue
        return tag["commit"]["sha"], name
    raise RuntimeError("Could not resolve a previous release tag.")


def get_commit_info(commit_hash, headers=None):
    api = f"{COMMIT_API}/{commit_hash}"
    res = requests.get(url=api, headers=headers, timeout=30)
    res.raise_for_status()
    return res.json()


def get_all_commit_info(since, headers=None):
    page = 1
    results = []

    while True:
        api = f"{COMMIT_API}?since={since}&per_page=100&page={page}"
        resp = requests.get(url=api, headers=headers, timeout=30)
        resp.raise_for_status()
        data = resp.json()

        if len(data) == 0:
            break

        results.extend(data)
        page += 1

    return results


def collate_release_info(commit_info_list):
    results = dict()
    pattern = r"\[[^\]]+\]"

    for commit_info in commit_info_list:
        author = commit_info["commit"]["author"]["name"]
        author_obj = commit_info.get("author")
        author_url = author_obj.get("html_url") if isinstance(author_obj, dict) else None
        msg = commit_info["commit"]["message"]
        match = re.search(pattern, msg)

        if match:
            tag = match.group().lstrip("[").rstrip("]").capitalize()
            if tag not in results:
                results[tag] = []
            results[tag].append((msg, author, author_url))

    return results


def generate_release_post_markdown(current_version, last_version, release_info):
    text = []

    highlights = "## What's Changed \n\n"
    text.append(highlights)

    for k, v in release_info.items():
        topic = f"### {k} \n"
        text.append(topic)

        for msg, author, author_url in v:
            msg = msg.split("\n")[0]

            if author_url:
                item = f"{msg} by [{author}]({author_url})\n"
            else:
                item = f"{msg} by {author}\n"
            text.append(f"- {item}")

        text.append("\n")

    text.append(
        f"**Full Changelog**: https://github.com/hpcaitech/ColossalAI/compare/{last_version}...{current_version}\n"
    )

    return text


if __name__ == "__main__":
    args = parse_args()
    token = os.environ["GITHUB_API_TOKEN"]
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
    }

    last_release_commit, last_version = get_latest_tag_commit(args.version, headers=headers)
    last_release_commit_info = get_commit_info(last_release_commit, headers=headers)
    last_release_date = last_release_commit_info["commit"]["author"]["date"]

    commit_info = get_all_commit_info(since=last_release_date, headers=headers)
    if commit_info:
        commit_info = commit_info[:-1]

    release_info = collate_release_info(commit_info)
    markdown_text = generate_release_post_markdown(args.version, last_version, release_info)

    with open(args.out, "w", encoding="utf-8") as f:
        for line in markdown_text:
            f.write(line)
