# sampling-defaults Specification

## Purpose

Определяет значение по умолчанию для количества шагов сэмплирования F5-TTS и возможность переопределить его через параметр командной строки.

## Requirements

### Requirement: Balanced sampling step default
The system SHALL use 32 sampling steps by default and SHALL allow the user to override the value with `--nfe-step`, including restoring 64 steps for maximum quality.

#### Scenario: Default step count
- **WHEN** the user runs generation without specifying `--nfe-step`
- **THEN** the model runs with 32 sampling steps

#### Scenario: Explicit step count override
- **WHEN** the user passes `--nfe-step 64`
- **THEN** the model runs with 64 sampling steps
