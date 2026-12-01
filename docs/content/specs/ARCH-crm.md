# CRM

## 1. Overview

The CRM (Cache Replacement Management) performs the following tasks:

- **Data prefetch:** Read weights/activations from memory to cache.
- **Proactive write-back:** Write activations from cache to memory.
- **Cache snooping:** Track IPU accesses to free cache banks.

**Internal structure:**

- External memory controller
- DMA state machine
- Double buffer configuration

> **Note:** The CRM does not act like a standard cache that uses fetch upon miss and
> write-back upon invalidate.

## Table of Contents

1. [Overview](#1-overview)
2. [Block Diagram](#2-block-diagram)
3. [Interfaces](#3-interfaces)
4. [Channels](#4-channels)
    - 4.1 [Channel Configuration](#41-channel-configuration)
    - 4.2 [Bank Configuration](#42-bank-configuration)
    - 4.3 [Channel Types](#43-channel-types)
5. [CRM Operations](#5-crm-operations)
    - 5.1 [TAG and Bank State](#51-tag-and-bank-state)
    - 5.2 [Read Table](#52-read-table)
    - 5.3 [Write Table](#53-write-table)
    - 5.4 [Scratchpad Table](#54-scratchpad-table)
    - 5.5 [Bank Ownership Transfer](#55-bank-ownership-transfer)
    - 5.6 [Compression and Expansion](#56-compression-and-expansion)
6. [Operation Timeline](#6-operation-timeline)

## 2. Block Diagram

![CRM block diagram](assets/crm-block-diagram.png)

## 3. Interfaces

| Name | Direction | Description |
|------|-----------|-------------|
| RISC Configuration | Input | The RISC-V writes the tables (section 4.1) and starts the CRM. |
| Cache interface | Bidirectional | Read and write interface of data to the cache. |
| IPU handshake | Bidirectional | In: the IPU address and table ID of each access. Out: publish bank state. |
| External Memory Interface | Bidirectional | Read and write interface for prefetch data and for write-back. |

## 4. Channels

### 4.1 Channel Configuration

| Field | Bits | Description |
|-------|------|-------------|
| `table_id` | 4 | The table that this channel handles. |
| `type` |  | `read`, `write` and `scratchpad`. |
| `dram_base_address` | 26 | Resolution of 1KB. |
| `table_size` | 24 | Resolution of 128 elements. |
| `xmem_bank_list[16]` | 4 | Ordered array of banks. |
| `channel_inherit_list[16]` | 4 | Ordered array of channels, one for each bank in `xmem_bank_list`. The channel that this channel inherits the bank from, or `no_name` when the bank is not inherited. |
| `xmem_num_of_banks` | 5 | Number of banks. |
| `external_memory_en` | 1 | Enables read and write to external memory: prefetch for a read and write-back. |
| `num_loops` | 8? | Number of times to read the table. |
| `jump_back` | 13 | The number of addresses that the IPU can go back after it reads an address. Example: `read_addr = 100` and `jump_back = 10`. The IPU cannot access addresses `0`-`90`. `jump_back` can be `INF`: the IPU can go back to any address of the table. |
| `num_bits` | 4 | The number of bits for each element. It is the compressed format of the elements that the IPU transfers. |

### 4.2 Bank Configuration

| Field | Bits | Description |
|-------|------|-------------|
| `last_channel_used` |  | The last channel that uses the bank in this kernel. After this table, no table in this kernel uses the bank. |

### 4.3 Channel Types

- 15 channels for each configuration. Each channel has the property `external_memory_en`.
- Each channel handles one data flow that relates to the active kernel.
- There are several types of channels:

    - **read:** Reads data from the dedicated banks of the table. Uses cache snooping for bank release.
      If `external_memory_en = 1`, prefetches data from external memory.

    - **write:** Writes data to the dedicated banks of the table. Uses cache snooping for release.
      If `external_memory_en = 1`, writes back data to external memory.

    - **scratchpad:** The IPU uses this table for temporary data. The IPU
      writes and reads it with random access. The CRM does no prefetch and
      no write-back on this table. The hint releases the banks. The table
      must be fully in the cache.

        > **Note:** We could have configured it as a read/write with `jump_back = INF` and `external_memory_en = 0`, but we keep this configuration for good practice.

## 5. CRM Operations

### 5.1 TAG and Bank State

```text
TAG = [table_id, virtual_address[23:10]]
```

`virtual_address` is in the context of the IPU and it is per table.

Each bank has this state:

| Field | Description |
|-------|-------------|
| `tag` | The TAG of the page that the bank holds. `FREE` when the bank holds no page. |
| `loop_count` | Starting from `0` to `num_loops - 1`. |
| `channel_id` | The table that uses the bank. |
| `in_use` | The bank is in use by the `channel_id`. |

<!--| `table_state` | The state of the table in `table_id` for the bank: `used` or `free`. | -->

The operations use these values:

```text
page_number       = virtual_address[23:10]
bank(page_number) = xmem_bank_list[page_number % xmem_num_of_banks]
snoop_address     = virtual_address - jump_back
loop_jump         = (biggest_address - jump_back > virtual_address)
last_page_of_bank = (bank.tag.page + xmem_num_of_banks >= page_num)
```

| Name | Description |
|------|-------------|
| `my_channel_id` | The channel that does the logic. |
| `page_num` | The number of pages of the table. |
| `snoop_address` | The CRM keeps a snoop address for the table and uses it to release banks. The IPU cannot access an address below `snoop_address` again. Thus, the CRM can release these addresses. |
| `table_snoop_loop` | The loop that the CRM does the snooping for. |
| `loop_jump` | When it is true, the CRM cleans all the banks. |
| `hint` | A hint from the IPU. The CRM uses this hint to release all the banks of the channel. |
| `bank.tag.page` | The page number in the tag of the bank. |
| `last_page_of_bank` | The bank holds the last page of the channel that uses this bank. |

> **Note:** The CRM releases a full bank only. Thus, the CRM releases a bank only when `snoop_address` crosses the end of that bank.

### 5.2 Read Table

#### 5.2.1 CRM Side

**Prefetch and tagging:**

The CRM does this logic for each page:

```text
for l in num_loops:
    for p in page_num:
        if (bank(p).channel_id == my_channel_id)
            if (bank(p).tag == FREE)
                if (external_memory_en == 1)
                    prefetch the page from external memory into the bank

                bank(p).tag = TAG
                bank(p).loop_count = l
```

**Snooping:**

The CRM does this logic for each bank:

```text
if ({bank.tag.page, 3FF} < snoop_address && bank.loop_count == table_snoop_loop)
    if (bank.loop_count == num_loops && last_page_of_bank)
        bank.in_use = False
        if (bank.channel_id == last_channel_used[bank])
            bank.channel_id = no_name
    bank.tag = FREE

if (loop_jump && bank.loop_count == table_snoop_loop)
    bank.tag = FREE
    table_snoop_loop++

if (hint)
    bank.tag = FREE
    bank.in_use = False
    if (bank.channel_id == last_channel_used[bank])
        bank.channel_id = no_name
```

#### 5.2.2 IPU Side

**IPU read:**

```text
if (bank(page_number).tag != TAG)
    IPU_stall
```

### 5.3 Write Table

#### 5.3.1 CRM Side

**Tagging:**

The CRM does this logic for each page in that order:

```text
for p in page_num:
    if (bank(p).channel_id == my_channel_id)
        if (bank(p).tag == FREE)
            bank(p).tag = TAG
```

**Snooping:**

```text
if ({bank.tag.page, 3FF} < snoop_address)
    if (external_memory_en == 1)
        write to external memory
    if (last_page_of_bank)
        bank.in_use = False
        if (bank.channel_id == last_channel_used[bank])
            bank.channel_id = no_name
    bank.tag = FREE

if (hint)
    if (external_memory_en == 1)
        write to external memory
    bank.tag = FREE
    bank.in_use = False
    if (bank.channel_id == last_channel_used[bank])
        bank.channel_id = no_name
```

#### 5.3.2 IPU Side

**IPU write:**

```text
if (bank(page_number).tag != TAG)
    IPU_stall
```

### 5.4 Scratchpad Table

**Tagging:**

The CRM does this logic for each page in that order:

```text
for p in page_num:
    if (bank(p).channel_id == my_channel_id)
        if (bank(p).tag == FREE)
            bank(p).tag = TAG
```

**Snooping:**

```text
if (hint)
    bank.tag = FREE
    bank.in_use = False
    if (bank.channel_id == last_channel_used[bank])
        bank.channel_id = no_name
```

### 5.5 Bank Ownership Transfer

Each bank has one owner channel at a time. `bank.channel_id` holds the owner.
A channel does tagging only on the banks that it owns (sections 5.2 to 5.4).

When the owner channel is done with a bank, it sets `bank.in_use = False`.
Then the CRM transfers the bank to the next channel.

```mermaid
stateDiagram-v2
    direction LR
    Owned: Owned, tag is FREE
    Tagged: Tagged, tag is TAG
    Released: Released, in_use is False
    NoOwner: No owner, channel_id is no_name

    Owned --> Tagged: Tagging
    Tagged --> Owned: Snooping releases the page
    Tagged --> Released: The channel is done with the bank
    Released --> Owned: Ownership transfer to the next channel
    Released --> NoOwner: The channel is last_channel_used
```

The CRM does this logic for each bank:

```text
for bank in xmem_bank_list:
    if (bank.in_use == False && channel_inherit_list[bank] == bank.channel_id)
        bank.channel_id = my_channel_id
        bank.in_use = True

    if (owner == bank.last_channel_used)
        bank.channel_id = owner of the bank in the next configuration
        bank.in_use = True
```

The CRM does not change the data in the bank at a transfer.

### 5.6 Compression and Expansion

In external memory, each element has `num_bits` bits. In the cache, each
element has 8 bits.

**Compression** (write-back, cache to external memory):

The CRM discards the `8 - num_bits` LSBs of each element.

```text
external_element = cache_element[7 : 8 - num_bits]
```

**Expansion** (prefetch, external memory to cache):

The CRM adds `8 - num_bits` zero bits at the LSB of each element.

```text
cache_element = {external_element, (8 - num_bits)'b0}
```

## 6. Operation Timeline

Each diagram shows the order of the operations for one bank. Time goes from top to bottom.

### 6.1 Read Channel

`external_memory_en == 1`.

```mermaid
sequenceDiagram
    participant IPU
    participant CRM
    participant BANK as XMEM bank
    participant EXT as External memory

    Note over CRM,BANK: The channel owns the bank and bank.tag is FREE
    IPU->>CRM: table_id and virtual_address of a read
    Note over IPU: bank.tag != TAG, IPU_stall
    CRM->>EXT: Read the page (prefetch)
    EXT-->>CRM: Page data
    CRM->>BANK: Write the page
    CRM->>BANK: bank.tag = TAG, bank.loop_count = l
    Note over IPU: bank.tag == TAG, the stall stops
    IPU->>BANK: Reads of the page
    Note over CRM: snoop_address = virtual_address - jump_back
    Note over CRM: snoop_address goes above the last address of the bank
    CRM->>BANK: bank.tag = FREE
    Note over CRM,BANK: The bank is ready for the next page of the channel
```

### 6.2 Write Channel

`external_memory_en == 1`.

```mermaid
sequenceDiagram
    participant IPU
    participant CRM
    participant BANK as XMEM bank
    participant EXT as External memory

    Note over CRM,BANK: The channel owns the bank and bank.tag is FREE
    CRM->>BANK: bank.tag = TAG
    IPU->>CRM: table_id and virtual_address of each write
    IPU->>BANK: Writes of the page
    Note over CRM: snoop_address = virtual_address - jump_back
    Note over CRM: snoop_address goes above the last address of the bank
    CRM->>BANK: Read the page
    CRM->>EXT: Write the page (write-back)
    CRM->>BANK: bank.tag = FREE
    Note over CRM,BANK: After the last page that uses the bank, bank.in_use = False
```

### 6.3 Bank Ownership Transfer

Channel A is a write channel. Channel B is a read channel that inherits the bank from channel A.
The two channels have `external_memory_en == 0`. Channel B is the `last_channel_used` of the bank.

```mermaid
sequenceDiagram
    participant IPU
    participant CRM
    participant BANK as XMEM bank

    Note over CRM,BANK: bank.channel_id = A and bank.tag is FREE
    CRM->>BANK: bank.tag = TAG of channel A
    IPU->>BANK: Writes of the page
    Note over CRM: Snooping of the last page that uses the bank, or hint, for channel A
    CRM->>BANK: bank.tag = FREE, bank.in_use = False
    Note over CRM,BANK: Ownership transfer. The data stays in the bank
    CRM->>BANK: bank.channel_id = B, bank.in_use = True
    CRM->>BANK: bank.tag = TAG of channel B (no prefetch)
    IPU->>BANK: Reads of the data that channel A wrote
    Note over CRM: Snooping of the last page that uses the bank, or hint, for channel B
    CRM->>BANK: bank.tag = FREE, bank.in_use = False
    CRM->>BANK: bank.channel_id = no_name
```

---
