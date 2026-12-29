# Agents

## Agent loop

An agent built on a language model repeats a loop: plan the steps, act by
calling a tool, observe the result, and decide the next step. The loop stops
when the model gives a final answer or a step limit is reached.

## Tools

A tool is a function the model can ask to run, such as a calculator or a
search over local notes. The result is returned to the model as an
observation.
