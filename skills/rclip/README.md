# rclip skill

This [Agent Skill](https://agentskills.io) teaches AI agents to use [rclip](https://github.com/yurijmikhalevich/rclip), a command-line tool that finds images on your computer, external drive, or NAS by what they show. Ask the agent to find photos of the beach, screenshots that show an error dialog, or pictures similar to one you have. rclip runs a CLIP model locally, so no image leaves your machine.

Install it in Claude Code:

```
/plugin install rclip --marketplace yurijmikhalevich/rclip
```

Or in other agents that support Agent Skills:

```
npx skills add yurijmikhalevich/rclip
```

The skill needs rclip 5 or later. See [rclip's installation instructions](https://github.com/yurijmikhalevich/rclip#installation).
