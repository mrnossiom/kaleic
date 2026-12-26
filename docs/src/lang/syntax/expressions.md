# Expressions

## Design

### Short-circuiting operators

`and` and `or` makes it clearer that they act on control flow as opposed to symbol binary operators.

```kalei
if condition and other_condition { }
if condition or other_condition { }
```
